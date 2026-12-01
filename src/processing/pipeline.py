"""Luồng xử lý hoàn chỉnh (đầu vào -> thuật toán -> kết quả -> tệp xuất).

Giao diện Streamlit, script thực nghiệm và kiểm thử tích hợp đều gọi các hàm ở đây,
nên ảnh hiển thị và tệp tải xuống luôn được tạo từ cùng một dữ liệu.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from src.algorithms.kmeans import FEATURES, ImageKMeansResult, segment_image_kmeans
from src.algorithms.otsu import MultiOtsuResult, OtsuResult, segment_image_multi_otsu, segment_image_otsu
from src.processing.filters import MORPH_OPERATIONS, apply_morphology, median_filter, validate_window_size
from src.processing.postprocessing import (
    colorize_labels,
    cutout_on_color,
    cutout_rgba,
    invert_mask,
    mask_from_labels,
    overlay_mask,
    suggest_foreground_clusters,
    validate_foreground_clusters,
)
from src.processing.preprocessing import ResizeInfo, limit_size, resize_to, to_grayscale
from src.utils.image_io import LoadedImage, matrix_to_csv_bytes, table_to_csv_bytes, to_json_bytes, to_png_bytes
from src.utils.metrics import compare_masks, foreground_ratio
from src.utils.masks import mask_to_bool

TIMING_SCOPE = ("Từ ảnh đã tiền xử lý đến kết quả trực tiếp của thuật toán (nhãn/ảnh tâm hoặc ảnh nhị phân); "
                "không gồm đọc tệp, resize/chuyển xám, chọn foreground, ảnh tách nền, biểu đồ và xuất tệp.")


@dataclass
class PreparedInput:
    image: np.ndarray  # ảnh dùng để xử lý (đã giới hạn kích thước), (H,W) hoặc (H,W,3)
    gray: np.ndarray  # ảnh xám tương ứng (H,W)
    resize: ResizeInfo
    gray_method: str
    name: str
    median_size: int = 1  # cửa sổ lọc trung vị tiền xử lý (1 = không lọc)
    source: np.ndarray | None = None  # ảnh đã giới hạn kích thước nhưng CHƯA lọc trung vị

    @property
    def is_color(self) -> bool:
        return self.image.ndim == 3

    @property
    def original(self) -> np.ndarray:
        """Ảnh nguồn (chưa lọc) dùng để hiển thị đối chiếu và lấy màu cho ảnh tách nền/overlay."""
        return self.image if self.source is None else self.source

    @property
    def is_filtered(self) -> bool:
        return self.median_size > 1


def prepare_input(loaded: LoadedImage, max_side: int, gray_method: str = "luminance",
                  median_size: int = 1) -> PreparedInput:
    """Giới hạn kích thước xử lý, lọc trung vị khử nhiễu (tuỳ chọn) và tính ảnh xám.

    Lọc trung vị được áp dụng lên ảnh đã thu nhỏ, trước cả hai thuật toán, nên Otsu và
    K-means luôn nhận cùng một ảnh đã khử nhiễu (``image``/``gray``). Ảnh chưa lọc được giữ
    ở ``source`` để hiển thị "Ảnh gốc" và để ảnh tách nền/overlay giữ nguyên pixel nguồn.
    """
    median_size = validate_window_size(median_size)
    source, info = limit_size(loaded.array, max_side, resample="area")
    source = np.ascontiguousarray(source)
    image = median_filter(source, median_size) if median_size != 1 else source
    return PreparedInput(
        image=np.ascontiguousarray(image),
        gray=to_grayscale(image, gray_method),
        resize=info,
        gray_method=gray_method,
        name=loaded.source_name,
        median_size=int(median_size),
        source=source,
    )


@dataclass(frozen=True)
class MaskPostprocess:
    """Hậu xử lý hình thái học cho mask đối tượng (mở/đóng/co/giãn, phần tử cấu trúc vuông)."""

    operation: str = "none"
    size: int = 3

    def __post_init__(self):
        if self.operation not in MORPH_OPERATIONS:
            raise ValueError(f"Phép hình thái học không hợp lệ: {self.operation!r}.")
        validate_window_size(self.size)

    def apply(self, mask: np.ndarray) -> np.ndarray:
        return mask if self.operation == "none" else apply_morphology(mask, self.operation, self.size)

    def as_dict(self) -> dict:
        return {"phep_hinh_thai": self.operation, "kich_thuoc": self.size}


NO_POSTPROCESS = MaskPostprocess()


def fit_ground_truth(gt: np.ndarray, prepared: PreparedInput) -> np.ndarray:
    """Đưa mask ground truth về đúng kích thước xử lý (nội suy láng giềng gần nhất)."""
    return _fit_reference_size(np.where(mask_to_bool(gt), np.uint8(255), np.uint8(0)), prepared)


def fit_trimap(trimap: np.ndarray, prepared: PreparedInput) -> np.ndarray:
    """Đưa trimap 0/128/255 về kích thước xử lý, giữ nguyên ba nhãn (láng giềng gần nhất)."""
    trimap = np.asarray(trimap)
    if trimap.ndim != 2 or trimap.dtype != np.uint8 or not np.all(np.isin(trimap, (0, 128, 255))):
        raise ValueError("Trimap phải là ma trận uint8 2 chiều chỉ chứa 0, 128 và 255.")
    return _fit_reference_size(trimap, prepared)


def _fit_reference_size(reference: np.ndarray, prepared: PreparedInput) -> np.ndarray:
    """Chỉ nhận tham chiếu ở kích thước xử lý hoặc đúng kích thước ảnh gốc."""
    w, h = prepared.resize.processed_size
    if reference.shape == (h, w):
        return reference
    ow, oh = prepared.resize.original_size
    if reference.shape != (oh, ow):
        raise ValueError(
            f"Kích thước ground truth {reference.shape[1]}x{reference.shape[0]} không khớp ảnh gốc {ow}x{oh}."
        )
    fitted = resize_to(reference, (w, h), "nearest")
    if fitted.max() < 255 and reference.max() == 255:
        raise ValueError("Toàn bộ đối tượng trong mask tham chiếu đã mất khi thu nhỏ. "
                         "Hãy tăng cạnh dài xử lý để đánh giá IoU/Dice.")
    return fitted


def original_size_png_files(source: np.ndarray, mask: np.ndarray, prefix: str,
                            images: dict[str, np.ndarray]) -> dict[str, tuple[bytes, str]]:
    """Khôi phục kết quả rời rạc bằng nearest và lấy lại màu pixel nguồn cho cutout."""
    size = (source.shape[1], source.shape[0])
    full_mask = resize_to(mask, size, "nearest")
    files = {f"{prefix}_{name}_original.png": (to_png_bytes(resize_to(image, size, "nearest")), "image/png")
             for name, image in images.items()}
    files[f"{prefix}_mask_original.png"] = (to_png_bytes(full_mask), "image/png")
    files[f"{prefix}_cutout_original.png"] = (to_png_bytes(cutout_rgba(source, full_mask)), "image/png")
    return files


# ------------------------------- K-means -------------------------------

@dataclass
class KMeansParams:
    k: int = 3
    feature: str = "rgb"  # 'rgb', 'lab' hoặc 'gray'
    max_iter: int = 100
    tol: float = 1e-4
    seed: int = 0
    init: str = "kmeans++"

    def as_dict(self) -> dict:
        return dict(k=self.k, feature=self.feature, max_iter=self.max_iter, tol=self.tol, seed=self.seed, init=self.init)


def run_kmeans(prepared: PreparedInput, params: KMeansParams) -> ImageKMeansResult:
    if params.feature not in FEATURES:
        raise ValueError(f"Loại đặc trưng không hợp lệ: {params.feature!r}.")
    feature = params.feature if prepared.is_color else "gray"
    data = prepared.image if feature in ("rgb", "lab") else prepared.gray
    return segment_image_kmeans(
        data, params.k, feature=feature, max_iter=params.max_iter, tol=params.tol, seed=params.seed, init=params.init
    )


@dataclass
class KMeansOutputs:
    segmented: np.ndarray
    label_color: np.ndarray
    mask: np.ndarray
    cutout_rgba: np.ndarray
    cutout_preview: np.ndarray
    overlay: np.ndarray
    foreground_clusters: list[int]
    raw_mask: np.ndarray | None = None  # mask trước hậu xử lý hình thái học
    postprocess: MaskPostprocess = NO_POSTPROCESS


def default_foreground(result: ImageKMeansResult) -> list[int]:
    return suggest_foreground_clusters(result.labels, result.core.k_effective)


def _mask_views(prepared: PreparedInput, mask: np.ndarray) -> dict[str, np.ndarray]:
    image = prepared.original
    return {"cutout_rgba": cutout_rgba(image, mask), "cutout_preview": cutout_on_color(image, mask),
            "overlay": overlay_mask(image, mask)}


def kmeans_outputs(prepared: PreparedInput, result: ImageKMeansResult, foreground_clusters,
                   postprocess: MaskPostprocess = NO_POSTPROCESS) -> KMeansOutputs:
    fg = validate_foreground_clusters(foreground_clusters, result.core.k_effective)
    raw_mask = mask_from_labels(result.labels, fg, n_clusters=result.core.k_effective)
    mask = postprocess.apply(raw_mask)
    return KMeansOutputs(
        segmented=result.segmented,
        label_color=colorize_labels(result.labels),
        mask=mask,
        **_mask_views(prepared, mask),
        foreground_clusters=fg,
        raw_mask=raw_mask,
        postprocess=postprocess,
    )


def cluster_table(result: ImageKMeansResult) -> list[dict]:
    core = result.core
    total = int(core.counts.sum())
    rows = []
    for i in range(core.k_effective):
        c = core.centers[i]
        row = {"Cụm": i}
        if c.size == 1:
            row["Tâm (mức xám)"] = round(float(c[0]), 2)
        elif result.feature == "lab":
            rgb = result.centers_rgb[i]
            row.update({"Tâm L*": round(float(c[0]), 2), "Tâm a*": round(float(c[1]), 2), "Tâm b*": round(float(c[2]), 2),
                        "Màu R": round(float(rgb[0]), 2), "Màu G": round(float(rgb[1]), 2), "Màu B": round(float(rgb[2]), 2)})
        else:
            row.update({"Tâm R": round(float(c[0]), 2), "Tâm G": round(float(c[1]), 2), "Tâm B": round(float(c[2]), 2)})
        row["Số pixel"] = int(core.counts[i])
        row["Tỷ lệ (%)"] = round(100.0 * core.counts[i] / total, 3)
        rows.append(row)
    return rows


def _preprocess_stats(prepared: PreparedInput) -> dict:
    if not prepared.is_filtered:
        return {"loc_trung_vi": "không"}
    k = prepared.median_size
    return {"loc_trung_vi": f"{k}x{k}",
            "anh_dau_vao_thuat_toan": "ảnh đã lọc trung vị",
            "nguon_mau_tach_nen_overlay": "ảnh gốc chưa lọc (giữ nguyên pixel nguồn)"}


def kmeans_stats(prepared: PreparedInput, params: KMeansParams, result: ImageKMeansResult, fg: list[int],
                 postprocess: MaskPostprocess = NO_POSTPROCESS) -> dict:
    core = result.core
    return {
        "thuat_toan": "K-means (tự cài đặt, Lloyd)",
        **_input_stats(prepared, postprocess),
        "tham_so": {**params.as_dict(), "feature_thuc_te": result.feature},
        "k_yeu_cau": core.k_requested,
        "k_thuc_te": core.k_effective,
        "so_vong_lap": core.n_iter,
        "hoi_tu": core.converged,
        "sse": core.sse,
        "sse_khoi_tao": core.initial_sse,
        "sse_theo_vong_lap": core.sse_history,
        "quy_uoc_sse": "Sau cập nhật tâm và gán lại nhãn gần nhất của mỗi vòng Lloyd; phần tử cuối bằng sse.",
        "do_dich_tam_theo_vong_lap": core.shift_history,
        "khong_gian_tam_cum": {"gray": "mức xám", "rgb": "RGB", "lab": "CIE L*a*b* (D65)"}[result.feature],
        "tam_cum": core.centers.tolist(),
        "mau_hien_thi_tam_cum_rgb": None if result.centers_rgb is None else result.centers_rgb.tolist(),
        "so_pixel_moi_cum": core.counts.tolist(),
        "thoi_gian_giay": core.elapsed_seconds,
        "pham_vi_thoi_gian": TIMING_SCOPE,
        "cum_doi_tuong": fg,
        "canh_bao": core.warnings,
    }


def kmeans_export_files(prepared: PreparedInput, params: KMeansParams, result: ImageKMeansResult,
                        out: KMeansOutputs) -> dict[str, tuple[bytes, str]]:
    """Tên tệp -> (nội dung, MIME)."""
    return {
        "kmeans_segmented.png": (to_png_bytes(out.segmented), "image/png"),
        "kmeans_label_map.png": (to_png_bytes(out.label_color), "image/png"),
        "kmeans_mask.png": (to_png_bytes(out.mask), "image/png"),
        "kmeans_cutout.png": (to_png_bytes(out.cutout_rgba), "image/png"),
        "kmeans_labels.csv": (matrix_to_csv_bytes(result.labels), "text/csv"),
        "kmeans_clusters.csv": (table_to_csv_bytes(cluster_table(result)), "text/csv"),
        "kmeans_stats.json": (to_json_bytes(kmeans_stats(prepared, params, result, out.foreground_clusters,
                                                         out.postprocess)),
                              "application/json"),
    }


# -------------------------------- Otsu ---------------------------------

POLARITIES = ("bright", "dark", "auto")


def suggest_dark_foreground(binary: np.ndarray) -> bool:
    """GỢI Ý (heuristic): True nếu lớp tối nên là đối tượng.

    Cùng quy tắc với gợi ý cụm của K-means (suggest_foreground_clusters): lớp xuất hiện ở viền ảnh
    nhiều hơn ở vùng trung tâm là nền. Nếu lớp sáng là nền thì đối tượng là lớp tối.
    Nếu ảnh nhị phân chỉ có một lớp, coi lớp duy nhất đó là nền.
    """
    labels = np.asarray(binary) > 0
    foreground = suggest_foreground_clusters(labels, 2)
    return foreground == [0] if foreground else bool(labels.flat[0])


@dataclass
class OtsuOutputs:
    result: OtsuResult
    threshold_used: int
    mode: str  # 'otsu' hoặc 'manual'
    invert: bool  # True = đối tượng là lớp tối (<= t)
    polarity: str  # 'bright' | 'dark' | 'auto' (lựa chọn của người dùng)
    binary: np.ndarray  # pixel > t -> 255 (chưa đảo)
    mask: np.ndarray  # mask đối tượng (đã áp dụng tuỳ chọn đảo)
    cutout_rgba: np.ndarray
    cutout_preview: np.ndarray
    overlay: np.ndarray
    foreground_ratio: float
    warnings: list[str] = field(default_factory=list)
    raw_mask: np.ndarray | None = None  # mask trước hậu xử lý hình thái học
    postprocess: MaskPostprocess = NO_POSTPROCESS


def run_otsu(prepared: PreparedInput, polarity: str = "bright", manual_threshold: int | None = None,
             postprocess: MaskPostprocess = NO_POSTPROCESS, *,
             auto_segmentation: tuple[OtsuResult, np.ndarray] | None = None) -> OtsuOutputs:
    """Otsu trên ảnh xám.

    polarity: 'bright' = đối tượng là lớp sáng (> t); 'dark' = lớp tối (<= t);
              'auto' = gợi ý theo viền ảnh (suggest_dark_foreground).
    manual_threshold: nếu khác None thì dùng ngưỡng thủ công để phân ngưỡng (ngưỡng Otsu vẫn được tính để đối chiếu).
    auto_segmentation: kết quả tự động đã tính trên cùng prepared.gray, để đổi lớp đối tượng.
    """
    if polarity not in POLARITIES:
        raise ValueError(f"polarity phải là một trong {POLARITIES}.")
    if auto_segmentation is None or manual_threshold is not None:
        res, binary = segment_image_otsu(prepared.gray, manual_threshold)
    else:
        res, binary = auto_segmentation
    t = res.threshold if manual_threshold is None else int(manual_threshold)
    warnings = list(res.warnings) if manual_threshold is None else []
    if manual_threshold is None and not res.valid:
        # Không suy diễn đối tượng từ một ảnh chỉ có một mức xám. Lựa chọn
        # sáng/tối vẫn được lưu, nhưng chỉ áp dụng khi có hai lớp hợp lệ.
        invert = False
        mask = np.zeros_like(binary)
        warnings.append("Otsu không chia được hai lớp: mask tự động được để trống (toàn nền), "
                        "không áp dụng lựa chọn lớp sáng/tối. Có thể dùng ngưỡng thủ công để đối chiếu.")
    else:
        invert = polarity == "dark" or (polarity == "auto" and suggest_dark_foreground(binary))
        mask = invert_mask(binary) if invert else binary
    raw_mask = mask
    mask = postprocess.apply(raw_mask)
    return OtsuOutputs(
        result=res,
        threshold_used=t,
        mode="otsu" if manual_threshold is None else "manual",
        invert=invert,
        polarity=polarity,
        binary=binary,
        mask=mask,
        **_mask_views(prepared, mask),
        foreground_ratio=foreground_ratio(mask),
        warnings=warnings,
        raw_mask=raw_mask,
        postprocess=postprocess,
    )


def _input_stats(prepared: PreparedInput, postprocess: MaskPostprocess) -> dict:
    return {
        "anh": prepared.name,
        "kich_thuoc_goc_WxH": list(prepared.resize.original_size),
        "kich_thuoc_xu_ly_WxH": list(prepared.resize.processed_size),
        "chuyen_xam": prepared.gray_method,
        "tien_xu_ly": _preprocess_stats(prepared),
        "hau_xu_ly_mask": postprocess.as_dict(),
    }


def otsu_stats(prepared: PreparedInput, out: OtsuOutputs) -> dict:
    r = out.result
    return {
        "thuat_toan": "Otsu (tự cài đặt từ histogram)",
        **_input_stats(prepared, out.postprocess),
        "che_do": out.mode,
        "nguong_otsu": r.threshold,
        "nguong_su_dung": out.threshold_used,
        "otsu_hop_le": r.valid,
        "quy_uoc": "pixel > nguong -> 255 (lớp C1)",
        "doi_tuong_la_lop": ("không xác định (mask tự động rỗng)" if out.mode == "otsu" and not r.valid
                            else "tối (<= ngưỡng)" if out.invert else "sáng (> ngưỡng)"),
        "lua_chon_cuc_tinh": out.polarity,
        "phuong_sai_giua_lop_max": r.max_variance,
        "phuong_sai_toan_phan": r.total_variance,
        "do_tach_eta": r.separability,
        "w0": r.weight0, "w1": r.weight1, "mu0": r.mean0,
        "mu1": None if np.isnan(r.mean1) else r.mean1,
        "nguong_dong_hang": r.tied_thresholds,
        "ty_le_foreground": out.foreground_ratio,
        "thoi_gian_giay": r.elapsed_seconds,
        "pham_vi_thoi_gian": TIMING_SCOPE,
        "canh_bao": out.warnings,
    }


def otsu_export_files(prepared: PreparedInput, out: OtsuOutputs) -> dict[str, tuple[bytes, str]]:
    hist_rows = [
        {"muc_xam": g, "so_pixel": int(out.result.histogram[g]),
         "sigma_B2": float(out.result.between_class_variance[g]),
         "hop_le": bool(out.result.valid_thresholds[g])}
        for g in range(256)
    ]
    return {
        "otsu_binary.png": (to_png_bytes(out.binary), "image/png"),
        "otsu_mask.png": (to_png_bytes(out.mask), "image/png"),
        "otsu_cutout.png": (to_png_bytes(out.cutout_rgba), "image/png"),
        "otsu_gray.png": (to_png_bytes(prepared.gray), "image/png"),
        "otsu_binary_matrix.csv": (matrix_to_csv_bytes(out.mask // 255), "text/csv"),
        "otsu_histogram.csv": (table_to_csv_bytes(hist_rows), "text/csv"),
        "otsu_stats.json": (to_json_bytes(otsu_stats(prepared, out)), "application/json"),
    }


def comparison_export_files(prepared: PreparedInput, params: KMeansParams, result: ImageKMeansResult,
                            km_out: KMeansOutputs, otsu_out: OtsuOutputs) -> dict[str, tuple[bytes, str]]:
    """Xuất đúng hai kết quả hiện tại; ZIP chứa đủ PNG, CSV và tham số của cả hai."""
    files = {**kmeans_export_files(prepared, params, result, km_out), **otsu_export_files(prepared, otsu_out)}
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for name, (data, _) in files.items():
            archive.writestr(name, data)
    return {
        "comparison_results.zip": (buffer.getvalue(), "application/zip"),
        **{name: files[name] for name in ("kmeans_mask.png", "otsu_mask.png", "kmeans_cutout.png", "otsu_cutout.png")},
    }


# ----------------------------- Multi-Otsu ------------------------------

@dataclass
class MultiOtsuOutputs:
    result: MultiOtsuResult
    labels: np.ndarray  # (H, W) uint8, lớp 0/1/2
    label_color: np.ndarray
    foreground_classes: list[int]
    mask: np.ndarray
    cutout_rgba: np.ndarray
    cutout_preview: np.ndarray
    overlay: np.ndarray
    foreground_ratio: float
    warnings: list[str] = field(default_factory=list)
    raw_mask: np.ndarray | None = None
    postprocess: MaskPostprocess = NO_POSTPROCESS


def run_multi_otsu(prepared: PreparedInput) -> tuple[MultiOtsuResult, np.ndarray]:
    """Hai ngưỡng Otsu (3 lớp) trên ảnh xám; trả (kết quả, ảnh nhãn 0/1/2)."""
    return segment_image_multi_otsu(prepared.gray)


def default_multi_otsu_foreground(labels: np.ndarray) -> list[int]:
    """Gợi ý lớp đối tượng theo cùng heuristic viền/trung tâm với K-means."""
    return suggest_foreground_clusters(labels, 3)


def multi_otsu_outputs(prepared: PreparedInput, result: MultiOtsuResult, labels: np.ndarray, foreground_classes,
                       postprocess: MaskPostprocess = NO_POSTPROCESS) -> MultiOtsuOutputs:
    fg = validate_foreground_clusters(foreground_classes, 3)
    raw_mask = mask_from_labels(labels, fg, n_clusters=3)
    mask = postprocess.apply(raw_mask)
    return MultiOtsuOutputs(
        result=result,
        labels=labels,
        label_color=colorize_labels(labels),
        foreground_classes=fg,
        mask=mask,
        **_mask_views(prepared, mask),
        foreground_ratio=foreground_ratio(mask),
        warnings=list(result.warnings),
        raw_mask=raw_mask,
        postprocess=postprocess,
    )


def multi_otsu_stats(prepared: PreparedInput, out: MultiOtsuOutputs) -> dict:
    r = out.result
    return {
        "thuat_toan": "Multi-Otsu 3 lớp (tự cài đặt, vét cạn O(256^2))",
        **_input_stats(prepared, out.postprocess),
        "nguong": list(r.thresholds),
        "hop_le": r.valid,
        "quy_uoc": "lớp 0: I <= t1; lớp 1: t1 < I <= t2; lớp 2: I > t2",
        "phuong_sai_giua_lop_max": r.max_variance,
        "phuong_sai_toan_phan": r.total_variance,
        "do_tach_eta": r.separability,
        "trong_so_lop": r.class_weights,
        "trung_binh_lop": [None if np.isnan(m) else m for m in r.class_means],
        "so_pixel_lop": r.class_counts,
        "so_cap_nguong_dong_hang": r.n_tied,
        "lop_doi_tuong": out.foreground_classes,
        "ty_le_foreground": out.foreground_ratio,
        "thoi_gian_giay": r.elapsed_seconds,
        "pham_vi_thoi_gian": TIMING_SCOPE,
        "canh_bao": out.warnings,
    }


def multi_otsu_export_files(prepared: PreparedInput, out: MultiOtsuOutputs) -> dict[str, tuple[bytes, str]]:
    return {
        "multiotsu_label_map.png": (to_png_bytes(out.label_color), "image/png"),
        "multiotsu_mask.png": (to_png_bytes(out.mask), "image/png"),
        "multiotsu_cutout.png": (to_png_bytes(out.cutout_rgba), "image/png"),
        "multiotsu_labels.csv": (matrix_to_csv_bytes(out.labels), "text/csv"),
        "multiotsu_stats.json": (to_json_bytes(multi_otsu_stats(prepared, out)), "application/json"),
    }


def mask_scores(mask: np.ndarray, gt: np.ndarray | None):
    return None if gt is None else compare_masks(mask, gt)
