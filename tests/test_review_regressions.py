"""Hồi quy từ review: mask xuất/nhập và gom pixel xám ở nhiều kiểu dữ liệu."""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.algorithms.kmeans import kmeans, unique_pixels
from src.algorithms.otsu import multi_otsu_from_histogram, otsu_from_histogram
from src.processing import pipeline
from src.processing.pipeline import otsu_export_files, prepare_input, run_otsu
from src.ui import state
from src.utils.image_io import InputError, load_image_bytes, load_mask_bytes, load_path, matrix_to_csv_bytes, to_png_bytes

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("suffix", ["png", "csv"])
@pytest.mark.parametrize("pixels", [
    np.array([[0, 1, 1], [1, 0, 1]], np.uint8),
    np.zeros((2, 3), np.uint8),
    np.ones((2, 3), np.uint8),
])
def test_logical_mask_files_preserve_foreground(suffix, pixels):
    data = to_png_bytes(pixels) if suffix == "png" else matrix_to_csv_bytes(pixels)
    np.testing.assert_array_equal(load_mask_bytes(data, f"mask.{suffix}"), pixels * 255)


@pytest.mark.parametrize("pixels", [[[0, 1, 1]], [[1, 1, 1]], [[0, 0, 0]]])
def test_16bit_logical_mask_is_not_quantized_to_background(pixels):
    buffer = io.BytesIO()
    Image.fromarray(np.array(pixels, np.uint16)).save(buffer, format="PNG")
    np.testing.assert_array_equal(load_mask_bytes(buffer.getvalue()), np.array(pixels) * 255)


@pytest.mark.parametrize("pixels", [[[0, 256]], [[256, 256]], [[1, 300]]])
def test_dark_16bit_gray_mask_is_not_misidentified_as_logical_after_quantization(pixels):
    buffer = io.BytesIO()
    Image.fromarray(np.array(pixels, np.uint16)).save(buffer, format="PNG")
    np.testing.assert_array_equal(load_mask_bytes(buffer.getvalue()), np.zeros((1, 2), np.uint8))


def test_gray_mask_image_still_uses_absolute_brightness_outside_logical_encoding():
    pixels = np.array([[0, 1, 127, 128, 200, 255]], np.uint8)
    np.testing.assert_array_equal(load_mask_bytes(to_png_bytes(pixels)), [[0, 0, 0, 255, 255, 255]])


@pytest.mark.parametrize("pixels", [[[0, 1, 2]], [[0, 127, 255]], [[0, 1, 255]]])
def test_ground_truth_csv_rejects_cluster_labels_or_grayscale_values(pixels):
    with pytest.raises(InputError, match="mask nhị phân"):
        load_mask_bytes(matrix_to_csv_bytes(np.array(pixels)), "labels.csv")


def test_ground_truth_csv_preserves_0255_mask():
    pixels = np.array([[0, 255, 255], [255, 0, 255]], np.uint8)
    np.testing.assert_array_equal(load_mask_bytes(matrix_to_csv_bytes(pixels), "mask.csv"), pixels)


def test_otsu_exported_csv_can_be_used_as_the_same_mask():
    prepared = prepare_input(load_path(ROOT / "data/sample_images/circle_black_on_white.png"), 800)
    out = run_otsu(prepared, polarity="dark")
    files = otsu_export_files(prepared, out)
    mask = load_mask_bytes(files["otsu_binary_matrix.csv"][0], "otsu_binary_matrix.csv")
    assert mask.any()
    np.testing.assert_array_equal(mask, out.mask)


@pytest.mark.parametrize("suffix", ["png", "csv"])
def test_comparison_accepts_logical_ground_truth_and_reports_real_scores(suffix):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state["_test_page"] = "compare"
    app.session_state["cmp_result_tab"] = "Đánh giá"
    app.session_state["sample_id"] = "circle_black_on_white"
    app.run()
    next(b for b in app.button if b.label.startswith("Chạy K-means")).click().run()
    gt = load_mask_bytes((ROOT / "data/ground_truth/circle_black_on_white_gt.png").read_bytes())
    pixels = gt // 255
    content = to_png_bytes(pixels) if suffix == "png" else matrix_to_csv_bytes(pixels)
    mime = "image/png" if suffix == "png" else "text/csv"
    app.file_uploader[0].set_value((f"logical_gt.{suffix}", content, mime)).run()
    assert not app.exception and not app.error
    assert any(f"ground truth tải lên (logical_gt.{suffix})" in c.value for c in app.caption)
    rows = next(df.value for df in app.dataframe if "IoU" in df.value.columns)
    np.testing.assert_array_equal(rows["IoU"], [1.0, 1.0])
    np.testing.assert_array_equal(app.session_state["cmp_uploaded_gt"]["mask"], gt)


@pytest.mark.parametrize("suffix", ["csv", "png"])
def test_comparison_rejects_multilevel_mask_without_using_sample_ground_truth(suffix):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state["_test_page"] = "compare"
    app.session_state["cmp_result_tab"] = "Đánh giá"
    app.session_state["sample_id"] = "circle_black_on_white"
    app.run()
    next(b for b in app.button if b.label.startswith("Chạy K-means")).click().run()
    assert any("IoU" in df.value.columns for df in app.dataframe)
    pixels = np.zeros((256, 256), dtype=np.uint8)
    pixels[0, :3] = (0, 128, 255)
    content = to_png_bytes(pixels) if suffix == "png" else matrix_to_csv_bytes(pixels)
    mime = "image/png" if suffix == "png" else "text/csv"
    app.file_uploader[0].set_value((f"multilevel.{suffix}", content, mime)).run()
    assert not app.exception
    assert any("mask nhị phân" in error.value for error in app.error)
    assert not any("IoU" in df.value.columns for df in app.dataframe)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float64, np.bool_])
def test_grayscale_grouping_preserves_noncontiguous_input_and_inverse(dtype):
    pixels = np.random.default_rng(16).integers(0, 256, (37, 53), dtype=np.uint8).astype(dtype)
    features = pixels.T.reshape(-1, 1)[::-2]  # negative stride, repeated and missing gray levels
    original = features.copy()
    values, inverse, counts = unique_pixels(features)
    expected = np.unique(features, axis=0, return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(values, expected[0])
    np.testing.assert_array_equal(inverse, expected[1].ravel())
    np.testing.assert_array_equal(counts, expected[2])
    np.testing.assert_array_equal(values[inverse], features)
    np.testing.assert_array_equal(features, original)


@pytest.mark.parametrize("value,gray", [(65535, 255), (32768, 128), (0, 0)])
def test_flat_16bit_manual_otsu_preserves_brightness(value, gray):
    buf = io.BytesIO()
    Image.fromarray(np.array([[value]], np.uint16)).save(buf, "PNG")
    prepared = prepare_input(load_image_bytes(buf.getvalue()), 128)
    out = run_otsu(prepared, polarity="bright", manual_threshold=127)
    assert prepared.gray.item() == gray
    assert out.mask.item() == out.cutout_rgba[0, 0, 3] == (255 if gray > 127 else 0)


def test_comparison_omits_scores_only_if_resizing_erases_foreground():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state["_test_page"] = "compare"
    app.session_state["cmp_result_tab"] = "Đánh giá"
    app.session_state["max_side"] = 128
    app.session_state["input_source"] = "Tải tệp lên"
    app.run()
    black = np.zeros((256, 256), np.uint8)
    app.file_uploader(key="uploader").set_value(("black.png", to_png_bytes(black), "image/png")).run()
    app.button(key="cmp_run").click().run()
    ref_key = next(u.key for u in app.file_uploader if u.key.startswith("cmp_gt_upload_"))
    app.file_uploader(key=ref_key).set_value(("empty.png", to_png_bytes(black), "image/png")).run()
    scores = next(df.value for df in app.dataframe if "IoU" in df.value.columns)
    assert (scores[["IoU", "Dice"]] == 1).all().all()
    gt = black.copy()
    gt[0, 0] = 255
    app.file_uploader(key=ref_key).set_value(("spot.png", to_png_bytes(gt), "image/png")).run()
    assert not app.exception and any("mất khi thu nhỏ" in e.value for e in app.error)
    assert not any("IoU" in df.value.columns for df in app.dataframe)


def test_trimap_losing_only_confirmed_foreground_cannot_be_scored():
    ref = np.array([[255, 0], [0, 128]], np.uint8)
    prep = prepare_input(load_image_bytes(to_png_bytes(ref)), 1)
    with pytest.raises(ValueError, match="mất khi thu nhỏ"):
        pipeline.fit_trimap(ref, prep)


def test_otsu_counts_and_fallback_ties():
    assert otsu_from_histogram(np.full(256, 256, np.float16)).threshold == 127
    histogram = np.bincount([7], minlength=256)
    assert otsu_from_histogram(histogram).tied_thresholds == []
    assert multi_otsu_from_histogram(histogram).n_tied == 0


def test_kmeans_precision_before_cast_and_during_accumulation():
    with pytest.raises(ValueError, match="float64"):
        kmeans([2**53, 2**53 + 1], 2)
    for values in ([1e16, 1, -1e16], [1e16, -1e16, 1]):
        result = kmeans(values, 1, tol=0)
        assert result.converged and result.centers.item() == 1 / 3


def test_sample_and_threshold_reuse_survive_reruns(monkeypatch):
    from unittest.mock import Mock

    reads = Mock(wraps=state.read_input_bytes)
    threshold = Mock(wraps=pipeline.segment_image_otsu)
    monkeypatch.setattr(state, "read_input_bytes", reads)
    monkeypatch.setattr(pipeline, "segment_image_otsu", threshold)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state["_test_page"] = "compare"
    app.session_state["sample_id"] = "multi_shapes_color"
    app.run()
    app.button(key="cmp_run").click().run()
    before = app.session_state["cmp_result"]["otsu"]
    app.radio(key="cmp_otsu_polarity").set_value("Lớp sáng (> t)").run()
    after = app.session_state["cmp_result"]["otsu"]
    assert not app.exception and after.result is before.result
    np.testing.assert_array_equal(after.mask, 255 - before.mask)
    assert threshold.call_count == 1
    assert sum(call.args[0].name == "multi_shapes_color.png" for call in reads.call_args_list) == 1


def test_manifest_recovers_when_restored(monkeypatch, tmp_path):
    manifest = state.MANIFEST_PATH.read_bytes()
    path = tmp_path / "samples.json"
    monkeypatch.setattr(state, "MANIFEST_PATH", path)
    assert state.load_manifest() == []
    path.write_bytes(manifest)
    assert state.load_manifest()
