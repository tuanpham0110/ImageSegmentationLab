"""Quản lý ảnh đầu vào dùng chung giữa các trang và bộ nhớ đệm kết quả.

Mỗi lần chạy thuật toán, kết quả được lưu trong st.session_state kèm "chữ ký" của đầu vào
(hash nội dung tệp + tên tệp + giới hạn kích thước + cách chuyển xám + lọc trung vị). Khi đầu vào đổi, chữ ký đổi
và kết quả cũ không được hiển thị/tải xuống nữa.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from src.processing.pipeline import PreparedInput, fit_ground_truth, prepare_input
from src.utils.image_io import InputError, LoadedImage, load_any, load_mask_bytes, load_path, read_input_bytes

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "samples.json"

MAX_SIDE_OPTIONS = [128, 256, 400, 600, 800, 1024, 1600, 2048]
DEFAULT_MAX_SIDE = 800
MEDIAN_OPTIONS = {1: "Không lọc", 3: "Trung vị 3×3", 5: "Trung vị 5×5", 7: "Trung vị 7×7"}
RESULT_KEYS = ("km_result", "otsu_result", "cmp_result")
# Ground truth người dùng tải lên ở trang So sánh. Lưu ngoài widget upload vì Streamlit
# xoá state của widget khi chuyển trang; gắn với chữ ký đầu vào để không dùng nhầm ảnh khác.
UPLOADED_GT_KEY = "cmp_uploaded_gt"


@dataclass
class InputContext:
    loaded: LoadedImage
    prepared: PreparedInput
    signature: str
    sample: dict | None  # mục trong samples.json nếu là ảnh mẫu
    ground_truth: np.ndarray | None  # mask GT ở kích thước xử lý (nếu có)
    ground_truth_warning: str | None = None
    ground_truth_path: Path | None = None  # tệp GT đã nạp, để biết khi nào được dùng lại
    ground_truth_stamp: tuple[int, int] | None = None  # (mtime_ns, size) của tệp GT khi nạp
    source_stamp: tuple[Path, tuple[int, int]] | None = None


def load_manifest() -> list[dict]:
    return _read_manifest(MANIFEST_PATH, _file_stamp(MANIFEST_PATH))


@st.cache_data(show_spinner=False, max_entries=1)
def _read_manifest(path: Path, stamp: tuple[int, int] | None) -> list[dict]:
    try:
        samples = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InputError(f"Không đọc được danh mục ảnh mẫu data/samples.json: {exc}.") from exc
    text_fields = ("id", "title", "kind", "file", "purpose", "expected")
    if not isinstance(samples, list) or any(
        not isinstance(s, dict)
        or any(not isinstance(s.get(key), str) or not s[key] for key in text_fields)
        or "ground_truth" not in s
        or (s["ground_truth"] is not None and not isinstance(s["ground_truth"], str))
        or not isinstance(s.get("suggested"), dict)
        or type(s["suggested"].get("k")) is not int
        or s["suggested"]["k"] < 1
        or s["suggested"].get("feature") not in ("rgb", "lab", "gray")
        for s in samples
    ):
        raise InputError("Danh mục ảnh mẫu data/samples.json sai cấu trúc hoặc thiếu trường bắt buộc.")
    if len({s["id"] for s in samples}) != len(samples):
        raise InputError("Danh mục ảnh mẫu data/samples.json có id trùng lặp.")
    return samples


load_manifest.clear = _read_manifest.clear


def sample_by_id(sid: str) -> dict | None:
    return next((s for s in load_manifest() if s["id"] == sid), None)


def _load(data: bytes, name: str) -> LoadedImage:
    # Ảnh gốc chỉ được giữ trong InputContext hiện tại của phiên, không đưa
    # nhiều ảnh giải mã (tới 120 MB/ảnh RGB) vào cache dùng chung.
    return load_any(data, name)


@st.cache_data(show_spinner=False, max_entries=4, ttl=300)
def _prepare(digest: str, name: str, max_side: int, gray_method: str, median_size: int,
             _loaded: LoadedImage) -> PreparedInput:
    # Digest và tên định danh ảnh đã giải mã, kể cả khi chỉ đổi tham số tiền xử lý.
    return prepare_input(_loaded, max_side, gray_method, median_size)


@st.cache_data(show_spinner=False, max_entries=32)
def thumbnail(path: str, size: int = 220) -> np.ndarray:
    loaded = load_path(path)
    img = Image.fromarray(loaded.array)
    resample = Image.Resampling.NEAREST if max(img.size) < size else Image.Resampling.BOX
    scale = size / max(img.size)
    return np.asarray(img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), resample))


def _file_stamp(path: Path | None) -> tuple[int, int] | None:
    """Dấu vết rẻ (một lần stat) để nhận ra tệp GT trên đĩa đã được sửa/thay."""
    if path is None:
        return None
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size


def build_context(data: bytes | Path, name: str, max_side: int, gray_method: str, sample: dict | None,
                  *, gt_path: Path | None = None, median_size: int = 1) -> InputContext:
    """Chuẩn bị ảnh nguồn và thử nạp mask tham chiếu tùy chọn."""
    current = get_context()
    stamp = _file_stamp(data) if isinstance(data, Path) else None
    source_stamp = (data, stamp) if stamp is not None else None
    if (source_stamp is not None and current is not None and current.source_stamp == source_stamp
            and current.loaded.source_name == name):
        digest = current.signature.split("|", 1)[0]
        loaded = current.loaded
    else:
        if isinstance(data, Path):
            try:
                data = read_input_bytes(data)
            except InputError as exc:
                raise InputError(f"Không đọc được dữ liệu ảnh mẫu. {exc}") from exc
        digest = hashlib.sha1(data).hexdigest()
        same_source = (current is not None and current.loaded.source_name == name
                       and current.signature.startswith(digest + "|"))
        loaded = current.loaded if same_source else _load(data, name)
    signature = f"{digest}|{max_side}|{gray_method}|m{median_size}|{name}"
    gt_stamp = _file_stamp(gt_path)
    if current is not None and current.signature == signature:
        if (current.source_stamp == source_stamp and current.sample == sample and current.ground_truth_path == gt_path
                and current.ground_truth_warning is None and current.ground_truth_stamp == gt_stamp):
            # Cùng ảnh, tiền xử lý và tệp GT chưa đổi: lượt rerun giao diện dùng lại ngữ cảnh,
            # không đọc/giải mã/kiểm tra CRC và co giãn lại GT của ảnh mẫu. GT lỗi lần trước
            # luôn được thử lại để sửa tệp trên đĩa có hiệu lực ngay.
            return current
        # Cùng ảnh và tiền xử lý: dùng mảng đã có trong phiên, tránh băm và đọc cache lần nữa.
        prepared = current.prepared
    else:
        prepared = _prepare(digest, name, max_side, gray_method, median_size, _loaded=loaded)
    gt, warning = None, None
    if gt_path is not None:
        try:
            mask = load_mask_bytes(read_input_bytes(gt_path), gt_path.name, strict=True)
            gt = fit_ground_truth(mask, prepared)
        except (ValueError, MemoryError) as exc:
            reason = str(exc) or "Không đủ bộ nhớ để xử lý mask."
            warning = f"Không dùng được mask tham chiếu của ảnh mẫu. {reason} Vẫn có thể phân đoạn và tải kết quả."
    return InputContext(loaded=loaded, prepared=prepared, signature=signature, sample=sample,
                        ground_truth=gt, ground_truth_warning=warning, ground_truth_path=gt_path,
                        ground_truth_stamp=gt_stamp, source_stamp=source_stamp)


def set_context(ctx: InputContext | None, error: str | None = None) -> None:
    for key in RESULT_KEYS:
        result = st.session_state.get(key)
        if result is not None and (ctx is None or result.get("signature") != ctx.signature):
            # Giữ dấu báo kết quả cũ, giải phóng mảng ảnh và bytes xuất.
            # Dấu stale ngăn khôi phục payload đã bỏ nếu người dùng chọn lại ảnh cũ.
            st.session_state[key] = {"signature": result.get("signature"), "_stale": True}
    uploaded_gt = st.session_state.get(UPLOADED_GT_KEY)
    if uploaded_gt is not None and (ctx is None or uploaded_gt.get("signature") != ctx.signature):
        # Ground truth tải lên chỉ đúng với ảnh/tiền xử lý đã dùng khi tải.
        st.session_state.pop(UPLOADED_GT_KEY, None)
    st.session_state["_input_ctx"] = ctx
    st.session_state["_input_error"] = error


def get_context() -> InputContext | None:
    return st.session_state.get("_input_ctx")


def get_input_error() -> str | None:
    return st.session_state.get("_input_error")


def store_result(key: str, signature: str, payload: dict) -> None:
    st.session_state[key] = {"signature": signature, **payload}


def get_result(key: str, signature: str) -> dict | None:
    """Trả về kết quả đã lưu nếu khớp với đầu vào hiện tại, ngược lại None."""
    res = st.session_state.get(key)
    if res is None or res.get("_stale") or res.get("signature") != signature:
        return None
    return res


def has_stale_result(key: str, signature: str) -> bool:
    res = st.session_state.get(key)
    return res is not None and (res.get("_stale", False) or res.get("signature") != signature)


# ---------------- Giữ giá trị widget qua điều hướng trang ----------------
# Streamlit xoá state của widget có key nếu widget không được vẽ trong một lượt chạy
# (ví dụ khi chuyển sang trang khác). Khi quay lại, widget dựng lại từ giá trị mặc định,
# làm lựa chọn của người dùng (cụm đối tượng, cực tính, tham số form) tự đổi.
# Hai hàm dưới lưu một bản sao ở key không phải widget (không bị xoá) và khôi phục lại.
_PERSIST_PREFIX = "_persist__"


def restore_widget(key: str, default) -> None:
    """Gọi TRƯỚC khi vẽ widget: khôi phục giá trị đã lưu, hoặc dùng mặc định nếu chưa có."""
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(_PERSIST_PREFIX + key, default)


def remember_widget(key: str) -> None:
    """Gọi SAU khi vẽ widget: lưu giá trị hiện tại vào bản sao bền."""
    if key in st.session_state:
        value = st.session_state[key]
        st.session_state[_PERSIST_PREFIX + key] = list(value) if isinstance(value, list) else value


def persistent_foreground(run: dict, key: str, options: list[int], default: list[int]) -> None:
    """Khôi phục lựa chọn cụm đối tượng từ payload kết quả (gắn với đúng ảnh và lần chạy)."""
    if key not in st.session_state:
        saved = run.get("foreground")
        st.session_state[key] = ([c for c in saved if c in options] if saved is not None
                                 else list(default))


def save_foreground(run: dict, fg) -> None:
    """Lưu lựa chọn hiện tại vào payload để giữ qua điều hướng và dùng cho dữ liệu xuất."""
    run["foreground"] = sorted(int(c) for c in fg)


def get_uploaded_gt(signature: str) -> dict | None:
    """Ground truth đã tải lên cho đúng đầu vào hiện tại hoặc None.

    Dạng {"name", "file_id", "mask", "error"}: tệp lỗi được lưu với mask = None và
    error = thông báo, để lỗi không biến mất khi chuyển trang rồi quay lại.
    """
    stored = st.session_state.get(UPLOADED_GT_KEY)
    if stored is None or stored.get("signature") != signature:
        return None
    return stored


def store_uploaded_gt(signature: str, name: str, file_id: str, mask: np.ndarray) -> None:
    st.session_state[UPLOADED_GT_KEY] = {"signature": signature, "name": name, "file_id": file_id,
                                         "mask": mask, "error": None}


def store_uploaded_gt_error(signature: str, name: str, file_id: str, error: str) -> None:
    """Ghi nhớ tệp ground truth lỗi; chỉ bị xoá khi bỏ/thay tệp hoặc đổi đầu vào."""
    st.session_state[UPLOADED_GT_KEY] = {"signature": signature, "name": name, "file_id": file_id,
                                         "mask": None, "error": error}


def clear_uploaded_gt() -> None:
    st.session_state.pop(UPLOADED_GT_KEY, None)


__all__ = [
    "InputContext", "InputError", "MAX_SIDE_OPTIONS", "DEFAULT_MAX_SIDE", "MEDIAN_OPTIONS", "DATA_DIR",
    "load_manifest", "sample_by_id", "thumbnail", "build_context", "set_context", "get_context",
    "get_input_error", "store_result", "get_result", "has_stale_result",
    "restore_widget", "remember_widget", "persistent_foreground", "save_foreground",
    "UPLOADED_GT_KEY", "get_uploaded_gt", "store_uploaded_gt", "store_uploaded_gt_error",
    "clear_uploaded_gt",
]
