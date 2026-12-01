"""Kiểm thử đọc/ghi ảnh, CSV và kiểm tra dữ liệu đầu vào."""

import io
import os
import stat

import numpy as np
import pytest
from PIL import Image

from src.processing.preprocessing import limit_size, to_grayscale
from src.utils import image_io
from src.utils.image_io import (
    InputError,
    load_any,
    load_csv_bytes,
    load_image_bytes,
    load_mask_bytes,
    load_path,
    matrix_to_csv_bytes,
    parse_csv_matrix,
    to_png_bytes,
    to_json_bytes,
)


def encode(img: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def test_png_rgb_roundtrip():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    loaded = load_image_bytes(to_png_bytes(arr), "a.png")
    assert loaded.file_format == "PNG"
    np.testing.assert_array_equal(loaded.array, arr)
    assert loaded.channels == 3 and loaded.width == 30 and loaded.height == 20


def test_png_grayscale():
    arr = np.arange(256, dtype=np.uint8).reshape(16, 16)
    loaded = load_image_bytes(to_png_bytes(arr), "g.png")
    assert loaded.array.ndim == 2
    np.testing.assert_array_equal(loaded.array, arr)


def test_jpeg_and_bmp_load():
    arr = np.zeros((32, 32, 3), np.uint8)
    arr[:, 16:] = (200, 30, 30)
    jpg = load_image_bytes(encode(Image.fromarray(arr), "JPEG", quality=95), "x.jpg")
    assert jpg.file_format == "JPEG" and jpg.array.shape == (32, 32, 3)
    assert abs(int(jpg.array[5, 25, 0]) - 200) < 10  # JPEG có mất mát nhẹ
    bmp = load_image_bytes(encode(Image.fromarray(arr), "BMP"), "x.bmp")
    np.testing.assert_array_equal(bmp.array, arr)


def test_rgb_with_equal_channels_becomes_gray():
    gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
    rgb = np.stack([gray] * 3, axis=-1)
    loaded = load_image_bytes(to_png_bytes(rgb), "eq.png")
    assert loaded.array.ndim == 2
    assert any("xám" in n for n in loaded.notes)


def test_alpha_is_composited_on_white():
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[..., 0] = 255  # đỏ
    rgba[:2, :, 3] = 255  # nửa trên đục, nửa dưới trong suốt
    loaded = load_image_bytes(to_png_bytes(rgba), "alpha.png")
    assert loaded.array.shape == (4, 4, 3)
    assert tuple(loaded.array[0, 0]) == (255, 0, 0)
    assert tuple(loaded.array[3, 3]) == (255, 255, 255)
    assert any("alpha" in n for n in loaded.notes)


def test_exif_orientation_applied():
    arr = np.zeros((10, 20, 3), np.uint8)  # rộng 20, cao 10
    arr[:, :5] = 255
    img = Image.fromarray(arr)
    exif = img.getexif()
    exif[0x0112] = 6  # xoay 90 độ theo chiều kim đồng hồ khi hiển thị
    loaded = load_image_bytes(encode(img, "JPEG", exif=exif.tobytes(), quality=95), "rot.jpg")
    assert loaded.array.shape[:2] == (20, 10)
    assert any("EXIF" in n for n in loaded.notes)


def test_invalid_file_rejected():
    with pytest.raises(InputError):
        load_image_bytes(b"day khong phai anh", "fake.png")
    with pytest.raises(InputError):
        load_image_bytes(b"", "empty.png")
    with pytest.raises(InputError):
        load_any(b"GIF89a", "anim.gif")


@pytest.mark.parametrize("damage", ["idat_crc", "no_iend", "missing_iend_crc", "iend_crc", "iend_length"])
def test_png_with_damaged_chunk_structure_is_rejected(damage):
    data = bytearray(to_png_bytes(np.arange(12, dtype=np.uint8).reshape(3, 4)))
    if damage == "no_iend":
        del data[-12:]
    elif damage == "missing_iend_crc":
        del data[-4:]
    elif damage == "iend_crc":
        data[-1] ^= 1
    elif damage == "iend_length":
        data[-9] = 1
    else:
        idat = data.index(b"IDAT")
        payload_size = int.from_bytes(data[idat - 4:idat], "big")
        data[idat + 4 + payload_size] ^= 1
    with pytest.raises(InputError, match="tệp hỏng"):
        load_image_bytes(bytes(data), "broken.png")


def test_unsupported_tiff_content_is_rejected_even_with_a_png_filename():
    data = encode(Image.fromarray(np.zeros((2, 3), dtype=np.uint8)), "TIFF")
    with pytest.raises(InputError, match="định dạng TIFF"):
        load_image_bytes(data, "wrong_extension.png")


def test_writing_png_to_a_read_only_path_preserves_existing_file(tmp_path):
    target = tmp_path / "result.png"
    original = to_png_bytes(np.zeros((2, 3), dtype=np.uint8))
    target.write_bytes(original)
    target.chmod(stat.S_IREAD)
    try:
        if os.access(target, os.W_OK):
            pytest.skip("Current account can write to the read-only test path")
        replacement = to_png_bytes(np.full((2, 3), 255, dtype=np.uint8))
        with pytest.raises(PermissionError):
            target.write_bytes(replacement)
        assert target.read_bytes() == original
    finally:
        target.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_load_path_reports_missing_and_unreadable_input(tmp_path, monkeypatch):
    path = tmp_path / "input.png"
    with pytest.raises(InputError, match="Không tìm thấy tệp 'input.png'"):
        load_path(path)

    def deny_read(*args, **kwargs):
        raise PermissionError("read access denied")

    monkeypatch.setattr(type(path), "open", deny_read)
    with pytest.raises(InputError, match="Không có quyền đọc tệp 'input.png'"):
        load_path(path)


def test_load_path_bounds_local_byte_read_before_decoding(tmp_path, monkeypatch):
    path = tmp_path / "input.csv"
    monkeypatch.setattr(image_io, "MAX_FILE_BYTES", 8)
    reads = []

    class TrackedReader(io.BytesIO):
        def read(self, size=-1):
            reads.append(size)
            return super().read(size)

    monkeypatch.setattr(type(path), "open", lambda self, *args, **kwargs: TrackedReader(b"1,2\n" * 10))
    with pytest.raises(InputError, match="quá lớn"):
        load_path(path)
    assert reads == [9]


def test_too_large_image_rejected(monkeypatch):
    monkeypatch.setattr(image_io, "MAX_DECODE_PIXELS", 1000)
    data = to_png_bytes(np.zeros((50, 50), np.uint8))
    with pytest.raises(InputError, match="quá lớn"):
        load_image_bytes(data, "big.png")


def test_csv_parsing_and_roundtrip():
    arr = np.array([[0, 128, 255], [1, 2, 3]], dtype=np.uint8)
    data = matrix_to_csv_bytes(arr)
    loaded = load_csv_bytes(data, "m.csv")
    np.testing.assert_array_equal(loaded.array, arr)
    assert loaded.file_format == "CSV"


@pytest.mark.parametrize("text", ["1;2;3\n4;5;6\n", "1\t2\t3\n4\t5\t6", "1 2 3\n4 5 6\n", "﻿1,2,3\n4,5,6,\n\n"])
def test_csv_delimiters(text):
    np.testing.assert_array_equal(parse_csv_matrix(text), [[1, 2, 3], [4, 5, 6]])


@pytest.mark.parametrize(
    "text,fragment",
    [
        ("1,2,3\n4,abc,6\n", "không phải số"),
        ("1,2,3\n4,300,6\n", "ngoài khoảng"),
        ("1,2,3\n4,-1,6\n", "ngoài khoảng"),
        ("1,2,3\n4,5\n", "cột"),
        ("1,2.5,3\n", "số nguyên"),
        ("1,,3\n", "Ô trống"),
        ('1,2,""\n3,4,""\n', "dòng 1, cột 3"),
        ('1,2," "\n3,4," "\n', "dòng 1, cột 3"),
        ("1,2, \n3,4, \n", "dòng 1, cột 3"),
        ("", "rỗng"),
    ],
)
def test_csv_errors(text, fragment):
    with pytest.raises(InputError, match=fragment):
        parse_csv_matrix(text)


def test_csv_non_utf8_rejected():
    with pytest.raises(InputError):
        load_csv_bytes(b"\xff\xfe\x00\x81", "bad.csv")


def test_grayscale_conversion():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [90, 90, 90]]], dtype=np.uint8)
    np.testing.assert_array_equal(to_grayscale(rgb, "luminance"), [[76, 150, 29, 90]])
    np.testing.assert_array_equal(to_grayscale(rgb, "average"), [[85, 85, 85, 90]])
    gray = np.zeros((2, 2), np.uint8)
    assert to_grayscale(gray) is gray or np.array_equal(to_grayscale(gray), gray)


def test_limit_size_keeps_aspect_ratio():
    img = np.zeros((300, 1200, 3), np.uint8)
    out, info = limit_size(img, 600)
    assert out.shape == (150, 600, 3)
    assert info.resized and info.original_size == (1200, 300) and info.processed_size == (600, 150)
    small, info2 = limit_size(np.zeros((10, 10), np.uint8), 600)
    assert small.shape == (10, 10) and not info2.resized


def test_save_and_reload_rgba_png():
    rgba = np.zeros((5, 6, 4), np.uint8)
    rgba[..., 3] = 128
    img = Image.open(io.BytesIO(to_png_bytes(rgba)))
    assert img.mode == "RGBA" and img.size == (6, 5)
    np.testing.assert_array_equal(np.asarray(img), rgba)


@pytest.mark.parametrize("text,fragment", [("9" * 400, "ngoài khoảng"),
                                         ("1.00000000000000001", "số nguyên"),
                                         ("255.00000000000000001", "ngoài khoảng"),
                                         ('"1,2', "CSV không hợp lệ"),
                                         ('0,"1\n2"', "không phải số"),
                                         ("9" * 150_000 + ",0", "CSV không hợp lệ")])
def test_csv_extreme_values_and_syntax_are_input_errors(text, fragment):
    with pytest.raises(InputError, match=fragment):
        parse_csv_matrix(text)


def test_csv_exact_integer_decimal_notation_is_preserved():
    np.testing.assert_array_equal(parse_csv_matrix("1.0000000000000000000,+002,-0,255.0"), [[1, 2, 0, 255]])


@pytest.mark.parametrize("mode,pixels,transparent", [
    ("L", [[0, 80]], 0),
    ("RGB", [[[255, 0, 0], [0, 60, 120]]], (255, 0, 0)),
])
def test_png_transparency_key_is_composited_on_white(mode, pixels, transparent):
    image = Image.fromarray(np.array(pixels, dtype=np.uint8))
    assert image.mode == mode
    loaded = load_image_bytes(encode(image, "PNG", transparency=transparent), "key.png")
    np.testing.assert_array_equal(loaded.array[0, 0], 255 if mode == "L" else [255, 255, 255])
    np.testing.assert_array_equal(loaded.array[0, 1], pixels[0][1])
    assert any("alpha" in note for note in loaded.notes)


def test_csv_cell_limit_is_checked_before_converting_an_oversized_row(monkeypatch):
    monkeypatch.setattr(image_io, "MAX_CSV_CELLS", 3)
    with pytest.raises(InputError, match="quá lớn"):
        parse_csv_matrix("1,2\ninvalid,4")


@pytest.mark.parametrize("key", [0, 65535])
def test_16bit_transparency_preserves_opaque_pixel_contrast(key):
    pixels = np.array([[key, 20000, 20050, 20100]], dtype=np.uint16)
    loaded = load_image_bytes(encode(Image.fromarray(pixels), "PNG", transparency=key), "depth.png")
    np.testing.assert_array_equal(loaded.array, [[255, 0, 128, 255]])
    assert any("alpha" in note for note in loaded.notes)
    assert any("16" in note for note in loaded.notes)


def test_all_transparent_16bit_gray_input_is_white():
    image = Image.fromarray(np.zeros((1, 2), dtype=np.uint16))
    loaded = load_image_bytes(encode(image, "PNG", transparency=0), "depth.png")
    np.testing.assert_array_equal(loaded.array, [[255, 255]])


@pytest.mark.parametrize("level,expected", [(0, 0), (32767, 0), (32768, 255), (65535, 255)])
def test_16bit_ground_truth_preserves_absolute_black_and_white(level, expected):
    data = encode(Image.fromarray(np.full((3, 4), level, np.uint16)), "PNG")
    np.testing.assert_array_equal(load_mask_bytes(data, "gt.png"), np.full((3, 4), expected, np.uint8))


@pytest.mark.parametrize("array", [np.array([[1.5]]), np.array([[np.nan]]), np.array([[np.inf]]),
                                   np.array([[-1]]), np.array([[256]]), np.zeros((2, 2, 5), np.uint8),
                                   np.empty((0, 2), np.uint8)])
def test_png_export_rejects_data_that_would_be_silently_changed(array):
    with pytest.raises(ValueError):
        to_png_bytes(array)


@pytest.mark.parametrize("matrix", [np.array([[1.5]]), np.array([[np.nan]]), np.array([[np.inf]]),
                                    np.array([[1j]]), np.array([["1"]]), np.empty((0, 2))])
def test_matrix_export_rejects_non_integer_or_empty_data(matrix):
    with pytest.raises(ValueError):
        matrix_to_csv_bytes(matrix)


def test_matrix_export_preserves_unsigned_integer_range():
    maximum = np.iinfo(np.uint64).max
    assert matrix_to_csv_bytes(np.array([[maximum]], np.uint64)) == f"{maximum}\n".encode()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), np.array([np.nan])])
def test_json_export_does_not_emit_nonstandard_numeric_literals(value):
    with pytest.raises(ValueError):
        to_json_bytes({"nested": {"value": value}})


def test_json_export_supports_numpy_boolean_values():
    import json

    assert json.loads(to_json_bytes({"valid": np.bool_(True)})) == {"valid": True}


# ---------------- Hồi quy: PNG màu 16 bit, CSV có dòng trống, hậu xử lý ----------------

def _png16(arr: np.ndarray, color_type: int, trns: tuple[int, ...] | None = None) -> bytes:
    """Tự mã hoá PNG 16 bit/kênh (Pillow không ghi được RGB/RGBA 16 bit)."""
    import struct
    import zlib

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    h, w = arr.shape[:2]
    raw = b"".join(b"\x00" + arr[y].astype(">u2").tobytes() for y in range(h))
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0))
    if trns is not None:
        out += chunk(b"tRNS", struct.pack(">" + "H" * len(trns), *trns))
    return out + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def test_16bit_rgb_png_with_transparency_key_is_rejected_not_misread():
    pixels = np.array([[[256, 256, 256], [1000, 2000, 3000]]])
    with pytest.raises(InputError, match="16 bit có khóa trong suốt"):
        load_image_bytes(_png16(pixels, 2, trns=(1000, 2000, 3000)), "key16.png")


@pytest.mark.parametrize("color_type,pixels", [
    (2, [[[0, 0, 0], [256, 256, 256]]]),
    (6, [[[0, 0, 0, 65535], [256, 256, 256, 65535]]]),
])
def test_dark_16bit_color_mask_does_not_become_logical_foreground(color_type, pixels):
    data = _png16(np.array(pixels, np.uint16), color_type)
    np.testing.assert_array_equal(load_mask_bytes(data), [[0, 0]])


@pytest.mark.parametrize("color_type,pixels", [
    (2, [[[0, 0, 0], [1, 1, 1]]]),
    (4, [[[0, 65535], [1, 65535]]]),
    (6, [[[0, 0, 0, 65535], [1, 1, 1, 65535]]]),
])
def test_16bit_color_ground_truth_preserves_native_logical_labels(color_type, pixels):
    data = _png16(np.array(pixels, np.uint16), color_type)
    np.testing.assert_array_equal(load_mask_bytes(data), [[0, 255]])


@pytest.mark.parametrize("color_type,channels", [(0, ()), (2, (0, 0)), (4, (65535,)), (6, (0, 0, 65535))])
@pytest.mark.parametrize("foreground", [1, 65535, 256, 65280])
def test_strict_16bit_ground_truth_checks_native_pixel_values(color_type, channels, foreground):
    def pixel(value):
        return (value,) + tuple(value if extra == 0 else extra for extra in channels)

    pixels = np.array([[pixel(0), pixel(foreground)]], dtype=np.uint16)
    data = _png16(pixels, color_type)
    if foreground in (1, 65535):
        np.testing.assert_array_equal(load_mask_bytes(data, strict=True), [[0, 255]])
    else:
        with pytest.raises(InputError, match="mask nhị phân"):
            load_mask_bytes(data, strict=True)


def test_strict_16bit_rgb_ground_truth_checks_low_bytes_of_each_channel():
    data = _png16(np.array([[[65535, 65534, 65535]]], dtype=np.uint16), 2)
    with pytest.raises(InputError, match="mask nhị phân"):
        load_mask_bytes(data, strict=True)


def test_strict_ground_truth_rejects_lossy_image_content_renamed_to_png():
    data = encode(Image.fromarray(np.array([[0, 255]], dtype=np.uint8)), "JPEG")
    with pytest.raises(InputError, match="PNG/BMP"):
        load_mask_bytes(data, "mask.png", strict=True)


@pytest.mark.parametrize("fmt,suffix", [("PNG", "png"), ("BMP", "bmp")])
def test_strict_ground_truth_accepts_only_one_binary_encoding(fmt, suffix):
    name = f"mask.{suffix}"
    for white in (1, 255):
        data = encode(Image.fromarray(np.array([[0, white, white]], dtype=np.uint8)), fmt)
        np.testing.assert_array_equal(load_mask_bytes(data, name, strict=True), [[0, 255, 255]])
    for mixed in ([[0, 1, 255]], [[0, 128, 255]], [[[0, 0, 0], [255, 0, 255]]]):
        data = encode(Image.fromarray(np.array(mixed, dtype=np.uint8)), fmt)
        with pytest.raises(InputError, match="mask nhị phân"):
            load_mask_bytes(data, name, strict=True)


@pytest.mark.parametrize("color_type,pixels,expected", [
    (2, [[[0, 0, 0], [65535, 32768, 512]]], [[[0, 0, 0], [255, 128, 2]]]),
    (6, [[[0, 0, 0, 65535], [65535, 0, 0, 65535]]], [[[0, 0, 0], [255, 0, 0]]]),
])
def test_16bit_color_png_is_reduced_to_8bit_with_explicit_note(color_type, pixels, expected):
    loaded = load_image_bytes(_png16(np.array(pixels), color_type), "deep.png")
    np.testing.assert_array_equal(loaded.array, expected)
    assert any("16 bit/kênh được giảm về 8 bit" in n for n in loaded.notes)


def test_16bit_grayscale_png_still_uses_contrast_stretch_without_color_note():
    loaded = load_image_bytes(_png16(np.array([[256, 257]]), 0), "gray16.png")
    np.testing.assert_array_equal(loaded.array, [[0, 255]])
    assert not any("giảm về 8 bit" in n for n in loaded.notes)


def test_8bit_png_has_no_16bit_note():
    loaded = load_image_bytes(to_png_bytes(np.zeros((2, 2, 3), np.uint8)), "a.png")
    assert not any("16 bit" in n for n in loaded.notes)


@pytest.mark.parametrize("text,fragment", [
    ("1,2\n\n3,x\n", "dòng 3, cột 2"),
    ("\n\n1,2\n3,4,5\n", "Dòng 4 có 3 cột, khác với 2 cột của dòng 3"),
    ("1 2\n   \n3 x\n", "dòng 3, cột 2"),
    ('"1",2\n\n"3\n",4\n5,x\n', "dòng 5, cột 2"),  # hàng 2 trải dòng 3–4 do ô trong dấu nháy
])
def test_csv_error_reports_physical_line_number_with_blank_lines(text, fragment):
    with pytest.raises(InputError, match=fragment):
        parse_csv_matrix(text)


@pytest.mark.parametrize("image", [
    np.array([[-1, 256]]),
    np.array([[1.5, 2.0]]),
    np.zeros((2, 2, 4), np.uint8),
    np.zeros((2, 2, 1), np.uint8),
    np.array([[np.nan, 0.0]]),
])
def test_postprocessing_rejects_invalid_images_instead_of_wrapping(image):
    from src.processing.postprocessing import cutout_rgba

    with pytest.raises(ValueError):
        cutout_rgba(image, np.ones(image.shape[:2], bool))


def test_postprocessing_accepts_integer_valued_non_uint8_images():
    from src.processing.postprocessing import cutout_rgba

    out = cutout_rgba(np.array([[0, 255]], dtype=np.int64), np.array([[True, False]]))
    np.testing.assert_array_equal(out, [[[0, 0, 0, 255], [255, 255, 255, 0]]])


# ---------------- Hồi quy: ground truth có vùng trong suốt (RISK-004) ----------------

def _transparent_masks():
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[1:3, 1:3] = (255, 255, 255, 255)
    la = Image.fromarray(np.dstack([np.full((2, 2), 255, np.uint8), np.array([[255, 0], [255, 255]], np.uint8)]), "LA")
    palette = Image.fromarray(np.array([[0, 1]], np.uint8), "P")
    palette.putpalette([0, 0, 0, 255, 255, 255])
    gray_key = Image.fromarray(np.array([[0, 255]], np.uint8), "L")
    gray16_key = Image.fromarray(np.array([[0, 65535]], np.uint16))
    return [
        to_png_bytes(rgba),
        encode(la, "PNG"),
        encode(palette, "PNG", transparency=0),
        encode(gray_key, "PNG", transparency=0),
        encode(gray16_key, "PNG", transparency=0),
    ]


@pytest.mark.parametrize("data", _transparent_masks(), ids=["rgba", "la", "palette_trns", "gray_trns", "gray16_trns"])
def test_ground_truth_with_transparency_is_rejected(data):
    with pytest.raises(InputError, match="vùng trong suốt"):
        load_mask_bytes(data, "gt.png")


def test_fully_opaque_rgba_ground_truth_is_accepted():
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[0, 0, :3] = 255
    np.testing.assert_array_equal(load_mask_bytes(to_png_bytes(rgba), "gt.png"), [[255, 0], [0, 0]])


@pytest.mark.parametrize("alpha", [65280, 65534, 0])
def test_16bit_rgba_ground_truth_checks_alpha_at_native_depth(alpha):
    # Pillow giảm 65280/65534 về 255: phải kiểm tra ở thang 0–65535 (P3).
    pixels = np.array([[[65535, 65535, 65535, 65535], [0, 0, 0, alpha]]])
    with pytest.raises(InputError, match="vùng trong suốt"):
        load_mask_bytes(_png16(pixels, 6), "gt16.png")


def test_fully_opaque_16bit_rgba_ground_truth_is_accepted():
    pixels = np.array([[[65535, 65535, 65535, 65535], [0, 0, 0, 65535]]])
    np.testing.assert_array_equal(load_mask_bytes(_png16(pixels, 6), "gt16.png"), [[255, 0]])


@pytest.mark.parametrize("alpha", [65280, 65534, 255, 0])
def test_16bit_la_ground_truth_checks_alpha_at_native_depth(alpha):
    pixels = np.array([[[65535, 65535], [0, alpha]]])
    with pytest.raises(InputError, match="vùng trong suốt"):
        load_mask_bytes(_png16(pixels, 4), "gt16.png")


def test_fully_opaque_16bit_la_ground_truth_is_accepted():
    pixels = np.array([[[65535, 65535], [0, 65535], [40000, 65535]]])
    np.testing.assert_array_equal(load_mask_bytes(_png16(pixels, 4), "gt16.png"), [[255, 0, 255]])


@pytest.mark.parametrize("color_type,pixels", [
    (6, [[[65535, 65535, 65535, 65535], [0, 0, 0, 65535]]] * 8),
    (4, [[[65535, 65535], [0, 65535]]] * 8),
])
def test_corrupt_16bit_alpha_ground_truth_is_reported_as_corrupt(color_type, pixels):
    data = _png16(np.array(pixels), color_type)
    idat = data.index(b"IDAT")
    truncated = data[:idat + 10] + data[idat + 10:-12][:3]  # cắt cụt luồng nén
    with pytest.raises(InputError, match="tệp hỏng"):
        load_mask_bytes(truncated, "gt16.png")


def test_16bit_alpha_ground_truth_is_rejected_if_exact_check_is_unavailable(monkeypatch):
    import src.utils.image_io as image_io

    monkeypatch.setattr(image_io, "_png16_low_bytes", lambda data: None)
    pixels = np.array([[[65535, 65535, 65535, 65535], [0, 0, 0, 65535]]])
    with pytest.raises(InputError, match="chưa kiểm tra chính xác"):
        load_mask_bytes(_png16(pixels, 6), "gt16.png")


def test_16bit_rgba_input_image_is_still_loaded():
    pixels = np.array([[[65535, 0, 0, 65280], [0, 0, 0, 65535]]])
    assert load_image_bytes(_png16(pixels, 6), "in16.png").array.shape == (1, 2, 3)


def test_input_image_transparency_is_still_composited_on_white():
    rgba = np.zeros((1, 2, 4), np.uint8)
    rgba[0, 1] = (10, 20, 30, 255)
    np.testing.assert_array_equal(load_image_bytes(to_png_bytes(rgba), "in.png").array, [[[255, 255, 255], [10, 20, 30]]])


# ---------------- Hồi quy: PNG xám 1/2/4 bit có khóa tRNS, CSV một cột có dấu nháy ----------------

def _png_low_bit_gray(bit_depth: int, values: list[int], key: int | None) -> bytes:
    """Tự mã hoá PNG xám 1/2/4 bit một hàng (Pillow không ghi được 2/4 bit kèm tRNS)."""
    import struct
    import zlib

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    bits = "".join(format(v, f"0{bit_depth}b") for v in values)
    bits += "0" * (-len(bits) % 8)
    row = b"\x00" + int(bits, 2).to_bytes(len(bits) // 8, "big")
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", len(values), 1, bit_depth, 0, 0, 0, 0))
    if key is not None:
        out += chunk(b"tRNS", struct.pack(">H", key))
    return out + chunk(b"IDAT", zlib.compress(row)) + chunk(b"IEND", b"")


@pytest.mark.parametrize("bit_depth", [1, 2, 4])
def test_low_bit_gray_png_transparency_key_is_composited_on_white(bit_depth):
    top = (1 << bit_depth) - 1
    values = [0, 1, top] if bit_depth > 1 else [0, 1, 0]
    loaded = load_image_bytes(_png_low_bit_gray(bit_depth, values, key=1), "low.png")
    # Mức 1 trong suốt -> trắng; các mức còn lại giữ thang 8 bit của Pillow.
    expected = [[0, 255, 255]] if bit_depth > 1 else [[0, 255, 0]]
    np.testing.assert_array_equal(loaded.array, expected)
    assert any("trong suốt" in n for n in loaded.notes)


@pytest.mark.parametrize("bit_depth", [1, 2, 4])
def test_low_bit_gray_ground_truth_with_transparency_key_is_rejected(bit_depth):
    with pytest.raises(InputError, match="vùng trong suốt"):
        load_mask_bytes(_png_low_bit_gray(bit_depth, [0, 1], key=1), "gt.png")


@pytest.mark.parametrize("bit_depth", [2, 4])
def test_low_bit_gray_key_matching_no_pixel_keeps_mask(bit_depth):
    top = (1 << bit_depth) - 1
    data = _png_low_bit_gray(bit_depth, [0, top], key=1)
    np.testing.assert_array_equal(load_mask_bytes(data, "gt.png"), [[0, 255]])
    np.testing.assert_array_equal(load_image_bytes(data, "in.png").array, [[0, 255]])


@pytest.mark.parametrize("bit_depth", [2, 4])
def test_low_bit_logical_mask_keeps_native_foreground(bit_depth):
    data = _png_low_bit_gray(bit_depth, [0, 1], key=None)
    for strict in (True, False):
        np.testing.assert_array_equal(load_mask_bytes(data, strict=strict), [[0, 255]])
    np.testing.assert_array_equal(load_image_bytes(data).array, [[0, 255 // (2**bit_depth - 1)]])
    with pytest.raises(InputError):
        image_io.load_trimap_bytes(data)


@pytest.mark.parametrize("text,expected", [
    ('"0"\n"255"\n', [[0], [255]]),
    ('"0"\n\n255\n', [[0], [255]]),
    ('"1\n"\n2\n', [[1], [2]]),  # ô trong dấu nháy trải hai dòng
    ("0\n255\n", [[0], [255]]),
    ("1 2\n3 4\n", [[1, 2], [3, 4]]),
])
def test_single_column_csv_keeps_csv_quoting(text, expected):
    np.testing.assert_array_equal(parse_csv_matrix(text), expected)


# ------------- Mask/trimap tham chiếu dùng chung cho giao diện và scripts -------------

def test_trimap_8bit_keeps_three_labels():
    pixels = np.array([[0, 128, 255], [255, 128, 0]], np.uint8)
    np.testing.assert_array_equal(image_io.load_trimap_bytes(to_png_bytes(pixels), "gt.png"), pixels)


@pytest.mark.parametrize("pixels", [[[0, 127, 255]], [[0, 1, 255]], [[0, 0, 0, 64]]])
def test_trimap_rejects_labels_outside_0_128_255(pixels):
    with pytest.raises(InputError, match="Trimap"):
        image_io.load_trimap_bytes(to_png_bytes(np.array(pixels, np.uint8)), "gt.png")


def test_trimap_16bit_gray_is_read_at_native_depth():
    # convert("L") của Pillow clip ảnh 16 bit (32896 -> 255): vùng biên bị nhận nhầm là đối tượng.
    ok = Image.fromarray(np.array([[0, 128 * 257, 65535]], np.uint16))
    np.testing.assert_array_equal(image_io.load_trimap_bytes(encode(ok, "PNG"), "gt16.png"), [[0, 128, 255]])
    bad = Image.fromarray(np.array([[0, 32768, 65535]], np.uint16))
    with pytest.raises(InputError, match="Trimap"):
        image_io.load_trimap_bytes(encode(bad, "PNG"), "gt16.png")


def test_trimap_16bit_rgb_checks_low_bytes_and_equal_channels():
    gray = np.array([[[0, 0, 0], [32896, 32896, 32896], [65535, 65535, 65535]]])
    np.testing.assert_array_equal(image_io.load_trimap_bytes(_png16(gray, 2), "gt16.png"), [[0, 128, 255]])
    tinted = np.array([[[0, 0, 0], [32896, 32896, 32897]]])
    with pytest.raises(InputError, match="ba kênh màu bằng nhau"):
        image_io.load_trimap_bytes(_png16(tinted, 2), "gt16.png")


@pytest.mark.parametrize("data", _transparent_masks(), ids=["rgba", "la", "palette_trns", "gray_trns", "gray16_trns"])
def test_trimap_with_transparency_is_rejected(data):
    with pytest.raises(InputError, match="trong suốt"):
        image_io.load_trimap_bytes(data, "gt.png")


def test_trimap_applies_exif_orientation():
    pixels = np.array([[0, 128, 255], [255, 255, 255]], np.uint8)
    img = Image.fromarray(pixels)
    exif = img.getexif()
    exif[0x0112] = 6  # hiển thị: xoay 90 độ theo chiều kim đồng hồ
    out = image_io.load_trimap_bytes(encode(img, "PNG", exif=exif.tobytes()), "gt.png")
    np.testing.assert_array_equal(out, np.rot90(pixels, -1))


@pytest.mark.parametrize("data,name,match", [
    (encode(Image.fromarray(np.zeros((4, 4), np.uint8)), "JPEG"), "gt.png", "PNG/BMP"),
    (b"0,128\n255,0\n", "gt.csv", "không được hỗ trợ"),
])
def test_trimap_accepts_only_png_or_bmp_content(data, name, match):
    with pytest.raises(InputError, match=match):
        image_io.load_trimap_bytes(data, name)


def test_reference_path_loaders_close_file_and_enforce_size_limit(tmp_path, monkeypatch):
    trimap = tmp_path / "trimap.png"
    trimap.write_bytes(to_png_bytes(np.array([[0, 128, 255]], np.uint8)))
    mask = tmp_path / "mask.png"
    mask.write_bytes(to_png_bytes(np.array([[0, 255]], np.uint8)))
    np.testing.assert_array_equal(image_io.load_trimap_path(trimap), [[0, 128, 255]])
    np.testing.assert_array_equal(image_io.load_mask_path(mask), [[0, 255]])
    with pytest.raises(InputError, match="nhị phân"):
        image_io.load_mask_path(trimap)  # mặc định strict: 128 không phải nhãn nhị phân
    trimap.unlink()  # Windows không xoá được tệp còn handle mở
    mask.unlink()
    big = tmp_path / "big.png"
    big.write_bytes(to_png_bytes(np.zeros((64, 64), np.uint8)))
    monkeypatch.setattr(image_io, "MAX_FILE_BYTES", 16)
    with pytest.raises(InputError, match="quá lớn"):
        image_io.load_trimap_path(big)


def test_fit_trimap_keeps_labels_and_checks_size():
    from src.processing.pipeline import fit_trimap, prepare_input

    prepared = prepare_input(load_image_bytes(to_png_bytes(np.zeros((4, 8), np.uint8)), "a.png"), 4)
    trimap = np.repeat(np.array([[0, 0, 128, 128, 255, 255, 0, 0]], np.uint8), 4, axis=0)
    fitted = fit_trimap(trimap, prepared)
    np.testing.assert_array_equal(fitted, np.repeat(np.array([[0, 128, 255, 0]], np.uint8), 2, axis=0))
    assert fit_trimap(fitted, prepared) is fitted
    with pytest.raises(ValueError, match="không khớp"):
        fit_trimap(np.zeros((3, 3), np.uint8), prepared)
    with pytest.raises(ValueError, match="0, 128 và 255"):
        fit_trimap(np.full((4, 8), 7, np.uint8), prepared)


def test_quality_study_reference_loader_uses_shared_strict_loaders(tmp_path):
    from scripts.run_quality_study import load_reference
    from src.processing.pipeline import prepare_input

    prepared = prepare_input(load_image_bytes(to_png_bytes(np.zeros((2, 4), np.uint8)), "a.png"), 4)
    trimap = tmp_path / "t.png"
    trimap.write_bytes(to_png_bytes(np.array([[0, 128, 255, 0]] * 2, np.uint8)))
    np.testing.assert_array_equal(load_reference(trimap, None, prepared, trimap=True), [[0, 128, 255, 0]] * 2)
    rgba = tmp_path / "rgba.png"
    rgba.write_bytes(to_png_bytes(np.zeros((2, 4, 4), np.uint8)))  # alpha = 0: trước đây bị bỏ qua âm thầm
    with pytest.raises(InputError, match="trong suốt"):
        load_reference(rgba, None, prepared, trimap=False)
    generated = np.zeros((2, 4), np.uint8)
    assert load_reference(None, generated, prepared, trimap=False) is generated
