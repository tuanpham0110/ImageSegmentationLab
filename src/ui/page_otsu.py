"""Trang Otsu Thresholding: histogram, ngưỡng tối ưu (2 lớp hoặc Multi-Otsu 3 lớp), tách nền, tải xuống."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.processing.pipeline import (
    TIMING_SCOPE,
    default_multi_otsu_foreground,
    multi_otsu_export_files,
    multi_otsu_outputs,
    otsu_export_files,
    run_multi_otsu,
    run_otsu,
)
from src.processing.postprocessing import cluster_palette_hex
from src.processing.preprocessing import GRAY_METHODS
from src.ui import components as ui
from src.ui.state import (
    get_result,
    has_stale_result,
    persistent_foreground,
    remember_widget,
    restore_widget,
    save_foreground,
    store_result,
)
from src.utils import visualization as viz
from src.utils.metrics import compare_masks

RESULT_KEY = "otsu_result"
POLARITY_OPTIONS = {
    "Gợi ý theo viền ảnh": "auto",
    "Lớp sáng (> t)": "bright",
    "Lớp tối (≤ t)": "dark",
}
CLASS_MODES = ["2 lớp — Otsu (1 ngưỡng)", "3 lớp — Multi-Otsu (2 ngưỡng)"]
DEFAULTS = {"otsu_classes": CLASS_MODES[0], "otsu_polarity": "Gợi ý theo viền ảnh", "otsu_mode": "Tự động (Otsu)",
            "otsu_manual_t": 128}
MODES = ["Tự động (Otsu)", "Thủ công (đối chiếu)"]
POLARITY_HELP = ("Otsu chỉ chia 2 lớp sáng/tối, không biết lớp nào là đối tượng. "
                 "'Gợi ý theo viền ảnh' (heuristic): lớp xuất hiện ở viền ảnh nhiều hơn ở vùng trung tâm là nền.")
CLASSES_HELP = ("Multi-Otsu tìm hai ngưỡng t1 < t2 cực đại phương sai giữa 3 lớp (vét cạn 256² cặp ngưỡng). "
                "Dùng khi ảnh có nhiều đối tượng ở các mức xám khác nhau — Otsu 2 lớp sẽ gộp lớp giữa vào nền "
                "hoặc vào đối tượng.")


def polarity_caption(out) -> str:
    if out.mode == "otsu" and not out.result.valid:
        return "Không có ngưỡng chia hai lớp; mask tự động được để trống."
    side = "lớp tối (≤ t)" if out.invert else "lớp sáng (> t)"
    how = " — theo gợi ý viền ảnh" if out.polarity == "auto" else ""
    return f"Đối tượng = {side}{how}."


def show_threshold_warnings(warnings: list[str], prefix: str = "") -> None:
    """Render partition warnings here and leave threshold ties to the threshold details."""
    for message in warnings:
        if "ngưỡng cùng đạt cực đại" not in message:
            st.warning(prefix + message)


DOWNLOAD_LABELS = {
    "otsu_binary.png": "⬇ Ảnh nhị phân (PNG)",
    "otsu_mask.png": "⬇ Mask đối tượng (PNG)",
    "otsu_cutout.png": "⬇ Ảnh tách nền RGBA (PNG)",
    "otsu_gray.png": "⬇ Ảnh xám (PNG)",
    "otsu_binary_matrix.csv": "⬇ Ma trận mask 0/1 (CSV)",
    "otsu_histogram.csv": "⬇ Histogram & σ²_B (CSV)",
    "otsu_stats.json": "⬇ Thông số & kết quả (JSON)",
}
MULTI_DOWNLOAD_LABELS = {
    "multiotsu_label_map.png": "⬇ Bản đồ 3 lớp (PNG)",
    "multiotsu_mask.png": "⬇ Mask đối tượng (PNG)",
    "multiotsu_cutout.png": "⬇ Ảnh tách nền RGBA (PNG)",
    "multiotsu_labels.csv": "⬇ Ma trận nhãn lớp 0/1/2 (CSV)",
    "multiotsu_stats.json": "⬇ Thông số & kết quả (JSON)",
}


def _reset_defaults() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    ui.reset_morphology("otsu")


def render() -> None:
    ui.page_header("Phân ngưỡng Otsu", "Tìm ngưỡng từ histogram mức xám rồi chọn lớp sáng hoặc tối để tách đối tượng.")
    ctx = ui.require_input()
    if ctx is None:
        return
    ui.input_summary(ctx)
    prep = ctx.prepared
    for k, v in DEFAULTS.items():
        restore_widget(k, v)

    left, right = ui.workspace("otsu")
    with left:
        # Các lựa chọn quyết định widget nào được dùng cần rerun ngay; thuật toán
        # vẫn chỉ chạy khi bấm nút. Form gom mọi widget sẽ để ngưỡng thủ công
        # và lựa chọn 2 lớp trông như có hiệu lực cả ở chế độ Multi-Otsu.
        with st.container(border=True, key="otsu-controls"):
            st.markdown("**Thiết lập Otsu**")
            classes = st.radio("Phương pháp", CLASS_MODES, key="otsu_classes", help=CLASSES_HELP,
                               format_func=lambda value: "Otsu · 2 lớp" if value == CLASS_MODES[0] else "Multi-Otsu · 3 lớp")
            mode = st.radio("Chế độ ngưỡng (2 lớp)", MODES, key="otsu_mode", horizontal=True,
                            disabled=classes == CLASS_MODES[1],
                            format_func=lambda value: "Tự động" if value == MODES[0] else "Thủ công")
            polarity = st.radio("Đối tượng cần tách (2 lớp)", list(POLARITY_OPTIONS), key="otsu_polarity",
                                disabled=classes == CLASS_MODES[1],
                                help=POLARITY_HELP,
                                format_func=lambda value: {"Gợi ý theo viền ảnh": "Đề xuất theo viền ảnh",
                                                           "Lớp sáng (> t)": "Đối tượng sáng", "Lớp tối (≤ t)": "Đối tượng tối"}[value])
            with st.expander("Ngưỡng thủ công & hậu xử lý", icon=":material/tune:"):
                manual_t = st.slider("Ngưỡng thủ công T", 0, 255, key="otsu_manual_t",
                                     disabled=classes == CLASS_MODES[1] or mode != MODES[1],
                                     help="Chỉ áp dụng khi chọn chế độ Thủ công ở bài toán 2 lớp.")
                post = ui.morphology_controls("otsu")
            if classes == CLASS_MODES[1]:
                st.caption("Hai ngưỡng được tìm tự động. Chọn lớp đối tượng sau khi chạy.")
            submitted = st.button("Chạy Otsu", type="primary", width="stretch")
        for k in DEFAULTS:
            remember_widget(k)
        st.button("Khôi phục mặc định", on_click=_reset_defaults, key="otsu_reset", type="tertiary", width="stretch")
        if prep.is_color:
            st.caption(f"Chuyển xám: {GRAY_METHODS[prep.gray_method]} (đổi ở thanh bên).")

    kind = "multi" if classes == CLASS_MODES[1] else "binary"
    manual = int(manual_t) if mode == MODES[1] and kind == "binary" else None
    chosen_polarity = POLARITY_OPTIONS[polarity] if kind == "binary" else None
    settings = (kind, manual, chosen_polarity, post)
    if submitted:
        try:
            with right, st.spinner("Đang phân ngưỡng…", show_time=True):
                if kind == "multi":
                    result, labels = run_multi_otsu(prep)
                    run_id = st.session_state.get("otsu_run_id", 0) + 1
                    st.session_state["otsu_run_id"] = run_id
                    payload = {"kind": "multi", "result": result, "labels": labels, "post": post, "run_id": run_id}
                else:
                    out = run_otsu(prep, polarity=chosen_polarity, manual_threshold=manual, postprocess=post)
                    payload = {"kind": "binary", "out": out}
        except (ValueError, MemoryError) as exc:
            st.session_state.pop(RESULT_KEY, None)
            right.error("Không phân ngưỡng được ảnh. Hãy kiểm tra dữ liệu hoặc giảm giới hạn cạnh dài. " + str(exc))
            return
        store_result(RESULT_KEY, ctx.signature, {**payload, "settings": settings})
        if payload["kind"] == "multi":
            r = payload["result"]
            if r.valid:
                st.toast(f"Multi-Otsu: (t1, t2) = {r.thresholds} ({r.elapsed_seconds * 1000:.1f} ms).", icon="✅")
            else:
                st.toast("Multi-Otsu không tìm được hai ngưỡng để chia ba lớp.", icon="⚠️")
        elif out.mode == "otsu" and not out.result.valid:
            st.toast("Otsu không chia được hai lớp; mask tự động được để trống.", icon="⚠️")
        else:
            st.toast(f"Ngưỡng sử dụng = {out.threshold_used} ({out.result.elapsed_seconds * 1000:.1f} ms).", icon="✅")

    run = get_result(RESULT_KEY, ctx.signature)
    with right:
        if run is None:
            ui.result_empty(prep, "Chạy Otsu", with_gray=True, stale=has_stale_result(RESULT_KEY, ctx.signature))
            return
        pending = run.get("settings") != settings
        if pending:
            ui.show_pending_settings("Chạy Otsu")
        if run.get("kind") == "multi":
            _render_multi(ctx, run, pending)
        else:
            _render_result(ctx, run, pending)


def _render_result(ctx, run: dict, pending: bool) -> None:
    out = run["out"]
    prep, r = ctx.prepared, out.result
    m = ui.metric_columns(5, "otsu")
    m[0].metric("Ngưỡng Otsu t*", r.threshold if r.valid else f"{r.threshold} (không hợp lệ)")
    m[1].metric("Ngưỡng dùng", f"{out.threshold_used}" + (" (thủ công)" if out.mode == "manual" else ""))
    m[2].metric("Độ tách η", f"{r.separability:.3f}", help="η = σ²_B(t*) / σ²_T, trong [0, 1]; càng gần 1 hai lớp càng tách biệt.")
    m[3].metric("Đối tượng", f"{out.foreground_ratio * 100:.1f}%", help="Tỷ lệ pixel đối tượng; phần còn lại là nền.")
    m[4].metric("Thời gian", f"{r.elapsed_seconds * 1000:.2f} ms", help=TIMING_SCOPE)
    st.caption(f"Quy ước: pixel > {out.threshold_used} → 255 (lớp C1, sáng). " + polarity_caption(out))
    if not pending and (r.valid or out.mode == "manual"):
        ui.run_state("Kết quả đã sẵn sàng", detail="Ngưỡng thủ công" if out.mode == "manual" else "Otsu tự động")
    show_threshold_warnings(out.warnings)

    tab_res, tab_hist, tab_dl = st.tabs(["Kết quả phân ngưỡng", "Histogram & phương sai", "Tải xuống"],
                                       key="otsu_result_tab", on_change="rerun")
    if tab_res.open:
        with tab_res:
            _show_segmentation(prep, out.binary, f"Ảnh nhị phân (> {out.threshold_used})", "otsu")
            _show_mask(ctx, out, out.postprocess)

    if tab_hist.open:
        with tab_hist:
            manual = out.threshold_used if out.mode == "manual" else None
            ui.show_figure(viz.histogram_figure(r.histogram, r.threshold if r.valid else None, manual))
            ui.show_figure(viz.variance_figure(r.between_class_variance, r.valid_thresholds, r.threshold if r.valid else None))
            if r.valid:
                stats = pd.DataFrame([
                    {"Lớp": f"C0 (≤ {r.threshold})", "Trọng số ω": round(r.weight0, 5), "Trung bình μ": round(r.mean0, 3),
                     "Số pixel": int(r.histogram[: r.threshold + 1].sum())},
                    {"Lớp": f"C1 (> {r.threshold})", "Trọng số ω": round(r.weight1, 5), "Trung bình μ": round(r.mean1, 3),
                     "Số pixel": int(r.histogram[r.threshold + 1 :].sum())},
                ])
                st.dataframe(stats, hide_index=True, width="stretch")
                st.caption(f"σ²_B(t*) = {r.max_variance:.3f} · σ²_T = {r.total_variance:.3f}. "
                           + (f"Có {len(r.tied_thresholds)} ngưỡng đồng hạng ({min(r.tied_thresholds)}–{max(r.tied_thresholds)}), "
                              "chọn một cực đại gần floor(trung bình) nhất; các khoảng có thể rời nhau."
                              if len(r.tied_thresholds) > 1 else "Ngưỡng cực đại là duy nhất."))
            with st.expander("Bảng histogram đầy đủ (256 mức)"):
                levels = np.arange(256)
                st.caption(f"Đủ 256 mức xám, gồm cả mức có h(g) = 0; ảnh có {np.count_nonzero(r.histogram)} mức xuất hiện. "
                           "σ²_B(g) = 0 tại ngưỡng làm một lớp rỗng (không hợp lệ).")
                st.dataframe(pd.DataFrame({"Mức xám g": levels, "h(g)": r.histogram,
                                           "σ²_B(g)": np.round(r.between_class_variance, 4)}),
                             hide_index=True, width="stretch", height=260)

    if tab_dl.open and not pending:
        with tab_dl:
            export_key = run["settings"]
            files = ui.cached_export_files(run, export_key, lambda: otsu_export_files(prep, out))
            if files is not None:
                ui.download_buttons(files, DOWNLOAD_LABELS, "otsu_dl")
                ui.offer_original_size_pngs(ctx, run, export_key, "otsu", out.mask, {"binary": out.binary})


def _render_multi(ctx, run: dict, pending: bool) -> None:
    prep, r, labels, post = ctx.prepared, run["result"], run["labels"], run["post"]
    t1, t2 = r.thresholds
    options = [i for i, count in enumerate(r.class_counts) if count > 0]
    fg_key = f"otsu_multi_fg_{run['run_id']}"
    if fg_key not in st.session_state:
        initial = run["foreground"] if "foreground" in run else default_multi_otsu_foreground(labels)
        persistent_foreground(run, fg_key, options, initial)

    m = ui.metric_columns(5, "multi-otsu")
    m[0].metric("Ngưỡng t1", t1 if r.valid else f"{t1} (dự phòng)")
    m[1].metric("Ngưỡng t2", t2 if r.valid else f"{t2} (dự phòng)")
    m[2].metric("Độ tách η", f"{r.separability:.3f}", help="η = σ²_B(t1, t2) / σ²_T, trong [0, 1].")
    m[4].metric("Thời gian", f"{r.elapsed_seconds * 1000:.2f} ms", help=TIMING_SCOPE)
    st.caption(f"Quy ước: lớp 0 = {{g ≤ {t1}}}, lớp 1 = {{{t1} < g ≤ {t2}}}, lớp 2 = {{g > {t2}}}.")
    show_threshold_warnings(r.warnings)

    if not pending and r.valid:
        ui.run_state("Kết quả đã sẵn sàng", detail="Multi-Otsu · ba lớp mức xám")
    palette = cluster_palette_hex(len(r.class_counts))
    legend = "".join(f"<span class='isl-chip'><span class='isl-swatch' aria-hidden='true' style='background:{palette[i]}'></span>Lớp {i}</span>"
                      for i in options)
    fg = st.multiselect("Lớp làm đối tượng (foreground)", options, format_func=lambda c: f"Lớp {c}", key=fg_key,
                        help="Chọn một hoặc nhiều lớp. Lựa chọn ban đầu là gợi ý theo viền ảnh.")
    save_foreground(run, fg)
    # Kết quả chỉ phụ thuộc tập lớp (không phụ thuộc thứ tự chọn); post cố định theo lần chạy.
    outputs_key = (tuple(sorted(fg)), post)
    try:
        out = ui.cached_outputs(run, outputs_key, lambda: multi_otsu_outputs(prep, r, labels, fg, post))
    except (ValueError, MemoryError) as exc:
        run.pop("_export_cache", None)
        st.error("Không tạo ảnh kết quả được. " + str(exc))
        return
    m[3].metric("Đối tượng", f"{out.foreground_ratio * 100:.1f}%")

    tab_res, tab_hist, tab_dl = st.tabs(["Kết quả 3 lớp", "Histogram", "Tải xuống"],
                                       key="multiotsu_result_tab", on_change="rerun")
    if tab_res.open:
        with tab_res:
            caption = "Nhãn 3 lớp · màu giả" if r.valid else "Nhãn dự phòng · màu giả"
            _show_segmentation(prep, out.label_color, caption, "multiotsu")
            st.html(f"<div class='isl-palette' aria-label='Chú giải bản đồ ba lớp'>{legend}</div>")
            if not fg:
                st.info("Chưa chọn lớp nào: mask rỗng (toàn nền).")
            _show_mask(ctx, out, post)

    if tab_hist.open:
        with tab_hist:
            if r.valid:
                ui.show_figure(viz.multi_histogram_figure(r.histogram, r.thresholds))
            else:
                ui.show_figure(viz.histogram_figure(r.histogram, title="Histogram 256 mức xám (thiếu ba lớp phân biệt)"))
            st.dataframe(pd.DataFrame([
                {"Lớp": f"Lớp {k}", "Trọng số ω": round(r.class_weights[k], 5),
                 "Trung bình μ": None if np.isnan(r.class_means[k]) else round(r.class_means[k], 3),
                 "Số pixel": r.class_counts[k]} for k in range(3)
            ]), hide_index=True, width="stretch")
            st.caption(f"σ²_B(t1, t2) = {r.max_variance:.3f} · σ²_T = {r.total_variance:.3f}. "
                       "Tìm kiếm vét cạn trên mọi cặp t1 < t2 bằng tổng tích luỹ: O(256²), không phụ thuộc kích thước ảnh."
                       + (f" Có {r.n_tied} cặp ngưỡng đồng hạng." if r.n_tied > 1 else ""))

    if tab_dl.open and not pending:
        with tab_dl:
            export_key = outputs_key
            files = ui.cached_export_files(run, export_key, lambda: multi_otsu_export_files(prep, out))
            if files is not None:
                ui.download_buttons(files, MULTI_DOWNLOAD_LABELS, "otsu_multi_dl")
                ui.offer_original_size_pngs(ctx, run, export_key, "multiotsu", out.mask, {"label_map": out.label_color})


def _show_segmentation(prep, image, caption: str, key: str) -> None:
    original, *processed = ui.source_panels(prep, with_gray=True)
    ui.show_images([original, (image, caption)])
    details = st.expander("Ảnh xám và tiền xử lý", key=f"{key}_input_details", icon=":material/tune:", on_change="rerun")
    if details.open:
        with details:
            ui.show_images(processed)


def _show_mask(ctx, out, post) -> None:
    mask_caption = "Mask đối tượng" if post.operation == "none" else "Mask sau hình thái học"
    st.markdown("**Đối tượng đã tách**")
    st.caption("Mask: trắng là đối tượng, đen là nền. Lớp phủ cam đánh dấu đối tượng trên ảnh gốc.")
    ui.show_images([(out.mask, mask_caption), (out.cutout_preview, "Ảnh tách nền (nền trắng)"),
                    (out.overlay, "Đối tượng tô màu trên ảnh gốc")], columns=3)
    if post.operation != "none":
        ui.show_image(out.raw_mask, "Mask trước hình thái học")
    if ctx.ground_truth is not None:
        s = compare_masks(out.mask, ctx.ground_truth)
        st.success(f"So với ground truth của ảnh mẫu: IoU = {s.iou:.4f} · Dice = {s.dice:.4f} · "
                   f"độ chính xác pixel = {s.pixel_accuracy:.4f}")
