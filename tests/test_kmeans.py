"""Kiểm thử thuật toán K-means tự cài đặt."""

import numpy as np
import pytest

from src.algorithms.kmeans import assign_labels, image_to_features, kmeans, segment_image_kmeans, unique_pixels, unique_rows


def two_blobs(n=200, seed=1):
    rng = np.random.default_rng(seed)
    a = rng.normal([20.0, 20.0], 2.0, (n, 2))
    b = rng.normal([200.0, 180.0], 2.0, (n, 2))
    return np.vstack([a, b])


def test_two_separated_groups_are_recovered():
    x = two_blobs()
    res = kmeans(x, 2, seed=0)
    assert res.k_effective == 2
    # Mỗi nhóm 200 điểm phải thuộc trọn một cụm
    assert len(set(res.labels[:200])) == 1
    assert len(set(res.labels[200:])) == 1
    assert res.labels[0] != res.labels[-1]
    np.testing.assert_allclose(res.centers[0], [20, 20], atol=1.0)
    np.testing.assert_allclose(res.centers[1], [200, 180], atol=1.0)
    assert res.converged


def test_hand_computed_1d_example():
    # Dữ liệu 1 chiều: {1, 2, 3} và {10, 11, 12} -> tâm 2 và 11, SSE = 2 * (1 + 0 + 1) = 4
    x = np.array([1, 2, 3, 10, 11, 12], dtype=float)
    res = kmeans(x, 2, seed=3)
    np.testing.assert_allclose(res.centers.ravel(), [2.0, 11.0])
    assert res.labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert res.sse == pytest.approx(4.0)


def test_k_larger_than_distinct_values_is_reduced_with_warning():
    x = np.array([0, 0, 0, 255, 255], dtype=float)
    res = kmeans(x, 5, seed=0)
    assert res.k_requested == 5
    assert res.k_effective == 2
    assert any("giảm" in w for w in res.warnings)
    assert sorted(res.centers.ravel().tolist()) == [0.0, 255.0]


def test_k_larger_than_number_of_samples():
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    res = kmeans(x, 8, seed=0)
    assert res.k_effective == 2
    assert res.sse == pytest.approx(0.0)


def test_uniform_image_gives_single_cluster():
    img = np.full((20, 30), 128, dtype=np.uint8)
    res = segment_image_kmeans(img, 3, feature="gray", seed=0)
    assert res.core.k_effective == 1
    assert np.all(res.labels == 0)
    assert np.all(res.segmented == 128)
    assert res.core.sse == 0.0


def test_empty_cluster_is_reinitialised():
    # Dữ liệu lệch có trọng số, tái lập được và thực sự tạo cụm rỗng sau cập nhật.
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 3)) * rng.lognormal(0, 2, (80, 1))
    weights = rng.integers(1, 1000, 80)
    res = kmeans(x, 8, weights=weights, seed=42, init="random", tol=0.0)
    assert any("lần cụm rỗng" in warning for warning in res.warnings)
    assert res.converged and res.counts.min() > 0
    assert res.counts.sum() == weights.sum()
    assert np.all(np.diff(res.sse_history) <= 1e-6)


def test_max_iter_is_respected():
    rng = np.random.default_rng(0)
    x = rng.random((5000, 3)) * 255
    res = kmeans(x, 8, max_iter=2, tol=0.0, seed=0, init="random")
    assert res.n_iter == 2
    assert not res.converged
    assert len(res.sse_history) == 2


def test_convergence_threshold_controls_stopping():
    rng = np.random.default_rng(0)
    x = rng.random((5000, 2)) * 255
    strict = kmeans(x, 5, max_iter=300, tol=0.0, seed=0)
    loose = kmeans(x, 5, max_iter=300, tol=50.0, seed=0)
    assert loose.converged and loose.n_iter <= strict.n_iter
    assert loose.shift_history[-1] <= 50.0


def test_seed_reproducibility():
    rng = np.random.default_rng(5)
    x = rng.random((3000, 3)) * 255
    a = kmeans(x, 4, seed=42)
    b = kmeans(x, 4, seed=42)
    np.testing.assert_array_equal(a.labels, b.labels)
    np.testing.assert_array_equal(a.centers, b.centers)


def test_sse_is_non_increasing():
    rng = np.random.default_rng(7)
    x = rng.random((4000, 3)) * 255
    res = kmeans(x, 6, seed=1, init="random", tol=0.0)
    diffs = np.diff(res.sse_history)
    assert np.all(diffs <= 1e-6 * res.sse_history[0])


def test_output_shapes_and_pixel_counts_rgb():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    res = segment_image_kmeans(img, 4, feature="rgb", seed=0)
    assert res.labels.shape == (37, 53)
    assert res.segmented.shape == (37, 53, 3)
    assert res.segmented.dtype == np.uint8
    assert res.core.counts.sum() == 37 * 53
    assert res.core.counts.tolist() == np.bincount(res.labels.ravel(), minlength=4).tolist()


def test_three_rgb_colors_recover_exact_partition_and_leave_input_unchanged():
    colors = np.array([[0, 0, 200], [200, 0, 0], [0, 200, 0]], dtype=np.uint8)
    expected_labels = np.array([[2, 0, 1, 2], [0, 0, 2, 1]])
    image = colors[expected_labels]
    snapshot = image.copy()
    first = segment_image_kmeans(image, 3, "rgb", seed=7)
    second = segment_image_kmeans(image, 3, "rgb", seed=7)
    np.testing.assert_array_equal(first.centers, colors)
    np.testing.assert_array_equal(first.labels, expected_labels)
    np.testing.assert_array_equal(second.labels, first.labels)
    np.testing.assert_array_equal(first.segmented, snapshot)
    np.testing.assert_array_equal(image, snapshot)
    assert first.core.counts.tolist() == [3, 2, 3]
    assert first.core.converged and first.core.sse == 0


def test_labels_consistent_with_centers_and_sse():
    rng = np.random.default_rng(3)
    x = rng.random((2000, 3)) * 255
    res = kmeans(x, 5, seed=0)
    labels, d2 = assign_labels(x, res.centers)
    np.testing.assert_array_equal(labels, res.labels)
    assert res.sse == pytest.approx(d2.sum())


def test_clusters_sorted_by_brightness():
    img = np.zeros((10, 30), dtype=np.uint8)
    img[:, 10:20] = 128
    img[:, 20:] = 250
    res = segment_image_kmeans(img, 3, feature="gray", seed=9)
    assert np.all(np.diff(res.centers.ravel()) > 0)
    assert res.labels[0, 0] == 0 and res.labels[0, 15] == 1 and res.labels[0, 25] == 2


def test_chunked_distance_equals_full():
    rng = np.random.default_rng(0)
    x = rng.random((1000, 3)) * 255
    c = rng.random((4, 3)) * 255
    l1, d1 = assign_labels(x, c, chunk_size=7)
    l2, d2 = assign_labels(x, c, chunk_size=10_000)
    np.testing.assert_array_equal(l1, l2)
    np.testing.assert_allclose(d1, d2)
    brute = ((x[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
    np.testing.assert_array_equal(l1, brute.argmin(axis=1))


def test_unique_rows_packed_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, (500, 3)).astype(float) * 60
    np.testing.assert_array_equal(unique_rows(x), np.unique(x, axis=0))


def test_weighted_equals_expanded_data():
    # Giá trị phân biệt + trọng số phải cho cùng nghiệm với dữ liệu khai triển (cùng tâm khởi tạo -> cùng kết quả)
    values = np.array([[0.0], [10.0], [20.0], [200.0], [210.0]])
    weights = np.array([5, 1, 3, 2, 4])
    expanded = np.repeat(values, weights, axis=0)
    a = kmeans(values, 2, weights=weights, init="random", seed=1)
    b = kmeans(expanded, 2, init="random", seed=1)
    np.testing.assert_allclose(a.centers, b.centers)
    assert a.sse == pytest.approx(b.sse)
    assert a.counts.tolist() == b.counts.tolist() == [9, 6]
    np.testing.assert_allclose(a.centers.ravel(), [(0 * 5 + 10 + 20 * 3) / 9, (200 * 2 + 210 * 4) / 6])


def test_image_result_is_exact_kmeans_on_all_pixels():
    """Kết quả trên ảnh (chạy trên giá trị phân biệt) phải là một điểm dừng hợp lệ của K-means trên mọi pixel."""
    rng = np.random.default_rng(11)
    img = (rng.integers(0, 6, (40, 50, 3)) * 50).astype(np.uint8)
    res = segment_image_kmeans(img, 4, feature="rgb", seed=2, tol=0.0)
    x = img.reshape(-1, 3).astype(float)
    labels, d2 = assign_labels(x, res.centers)
    np.testing.assert_array_equal(labels, res.labels.ravel())  # nhãn = tâm gần nhất của từng pixel
    assert res.core.sse == pytest.approx(d2.sum())  # SSE tính trên toàn bộ pixel
    for c in range(4):  # tâm = trung bình các pixel của cụm
        np.testing.assert_allclose(res.centers[c], x[labels == c].mean(axis=0), atol=1e-9)
    assert res.core.counts.sum() == img.shape[0] * img.shape[1]


def test_invalid_weights_rejected():
    with pytest.raises(ValueError):
        kmeans(np.arange(4.0), 2, weights=np.array([1, 1, 0, 1]))
    with pytest.raises(ValueError):
        kmeans(np.arange(4.0), 2, weights=np.ones(3))


@pytest.mark.parametrize("bad_k", [0, 2.5, -1, True, np.bool_(True), "3"])
def test_invalid_k_rejected(bad_k):
    with pytest.raises(ValueError):
        kmeans(np.arange(10.0), bad_k)


def test_k_has_no_artificial_upper_bound():
    # K-means tổng quát: K > 8 hợp lệ; K thực tế chỉ bị chặn bởi số giá trị phân biệt.
    data = np.arange(40.0)
    res = kmeans(data, 12, seed=0)
    assert res.k_effective == 12 and np.unique(res.labels).size == 12
    res = kmeans(np.arange(5.0), 12, seed=0)
    assert res.k_effective == 5 and res.warnings


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        kmeans(np.arange(10.0), 2, max_iter=0)
    with pytest.raises(ValueError):
        kmeans(np.arange(10.0), 2, tol=-1)
    with pytest.raises(ValueError):
        kmeans(np.array([1.0, np.nan]), 2)
    with pytest.raises(ValueError):
        segment_image_kmeans(np.zeros((4, 4), np.uint8), 2, feature="rgb")


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, True, None])
def test_invalid_chunk_size_is_rejected_before_assignment(chunk_size):
    x = np.arange(10.0)[:, None]
    with pytest.raises(ValueError, match="khối"):
        assign_labels(x, np.array([[0.0], [9.0]]), chunk_size=chunk_size)
    with pytest.raises(ValueError, match="khối"):
        kmeans(x, 2, chunk_size=chunk_size)


@pytest.mark.parametrize("params", [dict(tol=None), dict(tol="0.1"), dict(tol=np.nan),
                                    dict(tol=np.inf), dict(max_iter=True), dict(max_iter=1.5),
                                    dict(seed=-1), dict(seed=1.5), dict(seed=True)])
def test_invalid_parameter_types_are_rejected(params):
    with pytest.raises(ValueError):
        kmeans(np.arange(10.0), 2, **params)


@pytest.mark.parametrize("init", ["random", "kmeans++"])
def test_duplicate_pixels_do_not_create_duplicate_initial_centers(init):
    x = np.repeat([0.0, 128.0, 255.0], 100)
    result = kmeans(x, 8, seed=5, init=init)
    assert result.k_effective == 3 and result.converged
    assert np.unique(result.centers_history[0], axis=0).shape[0] == 3
    assert result.counts.tolist() == [100, 100, 100]


def test_empty_feature_dimension_is_rejected():
    with pytest.raises(ValueError, match="D >= 1"):
        kmeans(np.empty((4, 0)), 2)


@pytest.mark.parametrize("channels", [1, 3])
def test_compact_pixel_packing_preserves_values_counts_and_inverse(channels):
    rng = np.random.default_rng(99)
    pixels = rng.integers(0, 256, (2000, channels), dtype=np.uint8)
    pixels[1000:] = pixels[:1000]
    values, inverse, counts = unique_pixels(pixels)
    expected, expected_counts = np.unique(pixels, axis=0, return_counts=True)
    np.testing.assert_array_equal(values, expected)
    np.testing.assert_array_equal(values[inverse], pixels)
    np.testing.assert_array_equal(counts, expected_counts)
    image = pixels.reshape(40, 50, channels) if channels == 3 else pixels.reshape(40, 50)
    features = image_to_features(image, "rgb" if channels == 3 else "gray", dtype=np.uint8)
    assert features.dtype == np.uint8 and np.shares_memory(features, image)


def test_final_empty_cluster_is_reported_without_exceeding_iteration_budget():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 3)) * rng.lognormal(0, 2, (80, 1))
    weights = rng.integers(1, 1000, 80)
    result = kmeans(x, 8, weights=weights, seed=42, init="random", max_iter=1, tol=1000.0)
    assert result.n_iter == 1 and result.counts.min() == 0
    assert not result.converged
    assert any("Kết quả cuối còn" in warning for warning in result.warnings)
    labels, distances = assign_labels(x, result.centers)
    np.testing.assert_array_equal(labels, result.labels)
    assert result.sse == pytest.approx(np.dot(weights, distances))


def test_distance_assignment_accepts_uint8_without_integer_overflow():
    pixels = np.array([[30], [210]], dtype=np.uint8)
    centers = np.array([[20], [220]], dtype=np.uint8)
    labels, distances = assign_labels(pixels, centers)
    np.testing.assert_array_equal(labels, [0, 1])
    np.testing.assert_array_equal(distances, [100.0, 100.0])


@pytest.mark.parametrize("data,centers", [
    (np.empty((0, 1)), np.ones((1, 1))), (np.ones((1, 2)), np.ones((1, 1))),
    (np.ones((1, 1)), np.empty((0, 1))), (np.array([[np.nan]]), np.ones((1, 1))),
    (np.ones((1, 1)), np.array([[np.inf]])), (np.array([[1j]]), np.ones((1, 1))),
])
def test_distance_assignment_rejects_invalid_features_or_centers(data, centers):
    with pytest.raises(ValueError):
        assign_labels(data, centers)


@pytest.mark.parametrize("offset", [0.0, 1e9, 1e10])
def test_distance_assignment_preserves_small_distances_at_large_offsets(offset):
    data = np.arange(21, dtype=float)[:, None] + offset
    centers = np.array([[0.0], [10.0], [20.0]]) + offset
    squared = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels, distances = assign_labels(data, centers, chunk_size=7)
    np.testing.assert_array_equal(labels, squared.argmin(axis=1))
    np.testing.assert_array_equal(distances, squared.min(axis=1))


def test_final_labels_use_sorted_center_order_to_break_distance_ties():
    rng = np.random.default_rng(44)
    data = rng.integers(0, 20, 20)
    result = kmeans(data, 3, seed=44, init="random", max_iter=1)
    labels, distances = assign_labels(data[:, None], result.centers)
    np.testing.assert_array_equal(result.labels, labels)
    np.testing.assert_array_equal(result.counts, np.bincount(labels, minlength=3))
    assert result.sse == pytest.approx(distances.sum())


@pytest.mark.parametrize("bad", [np.array([1 + 2j, 3 + 4j]), np.array(["1", "3"])])
def test_kmeans_does_not_silently_coerce_non_real_data_or_weights(bad):
    with pytest.raises(ValueError):
        kmeans(bad, 2)
    with pytest.raises(ValueError):
        kmeans(np.array([1.0, 3.0]), 2, weights=bad)


def test_large_integral_weights_do_not_wrap_counts_to_negative_int64():
    weights = np.array([2.0**63, 2.0**63])
    result = kmeans(np.array([0.0, 10.0]), 1, weights=weights)
    assert result.counts[0] == weights.sum()
    assert np.all(result.counts > 0)
    np.testing.assert_allclose(result.centers, [[5.0]])
    assert result.sse == pytest.approx(25.0 * weights.sum())


@pytest.mark.parametrize("data,k,weights", [
    (np.array([1e308, 1e308]), 1, None),
    (np.array([-1e200, 1e200]), 2, None),
    (np.array([0.0, 10.0]), 1, np.array([1e308, 1e308])),
    (np.array([0.0, 10.0]), 1, np.array([1e307, 1e307])),
])
def test_kmeans_rejects_arithmetic_overflow_instead_of_returning_nonfinite_results(data, k, weights):
    with pytest.raises(ValueError):
        kmeans(data, k, weights=weights)


def test_assignment_rejects_unrepresentable_squared_distance():
    with pytest.raises(ValueError):
        assign_labels(np.array([[0.0]]), np.array([[1e200], [2e200]]))


def test_converged_centers_are_means_of_returned_labels_with_equidistant_points():
    # Hồi quy: 80 cách đều 0 và 160; trước đây nhãn cuối đổi cách phá hoà nhưng tâm không cập nhật.
    data = np.array([0.0, 80.0, 160.0, 240.0])
    result = kmeans(data, 2)
    assert result.converged
    np.testing.assert_array_equal(result.labels, [0, 0, 1, 1])
    np.testing.assert_allclose(result.centers, [[40.0], [200.0]])
    assert result.sse == pytest.approx(6400.0)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("init", ["kmeans++", "random"])
def test_reported_convergence_implies_centers_match_label_means(seed, init):
    data = np.random.default_rng(seed).integers(0, 8, 40).astype(float) * 40  # nhiều điểm cách đều
    result = kmeans(data, 3, seed=seed, init=init)
    assert result.converged  # dữ liệu nhỏ, max_iter = 100: phải hội tụ thật
    for j in range(result.k_effective):
        assert result.centers[j, 0] == pytest.approx(data[result.labels == j].mean(), abs=1e-4)


def test_tol_stop_with_label_flip_keeps_iterating_instead_of_giving_up():
    # Vòng 2 dịch tâm 1.5 <= tol nhưng phép gán tiếp theo còn đổi nhãn: không được dừng/báo hội tụ ở đó.
    data = np.array([15.0, 19.0, 5.0, 4.0, 15.0, 16.0])
    result = kmeans(data, 2, tol=2.0, init="random", seed=10)
    assert result.shift_history[1] <= 2.0
    assert result.converged and result.n_iter == 4
    np.testing.assert_array_equal(result.labels, [1, 1, 0, 0, 1, 1])
    np.testing.assert_allclose(result.centers.ravel(), [4.5, 16.25])
    assert not any("Chưa hội tụ" in w for w in result.warnings)


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_lab_kmeans_pp_skips_row_unique_without_changing_result(monkeypatch, seed):
    # sRGB -> Lab là đơn ánh nên các màu RGB phân biệt vẫn là các dòng Lab phân biệt:
    # K-means++ trên Lab không cần np.unique theo hàng (tốn ~26% thời gian với ảnh lớn).
    import src.algorithms.kmeans as km

    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (48, 40, 3), dtype=np.uint8)
    img[:12] = 40  # thêm nhiều pixel lặp để trọng số khác 1
    values, inverse, counts = unique_pixels(image_to_features(img, "rgb", dtype=np.uint8))
    lab = km.rgb_to_lab(values)
    # Đường cũ: _kmeans tự gọi unique_rows trên các vector Lab.
    expected = km._kmeans(lab, 4, 100, 1e-4, seed, "kmeans++", km.DEFAULT_CHUNK_SIZE, counts,
                          km.LIGHTNESS_ORDER, already_unique=False)

    def fail(_data):
        raise AssertionError("unique_rows không được gọi cho Lab + K-means++")

    monkeypatch.setattr(km, "unique_rows", fail)
    result = segment_image_kmeans(img, 4, "lab", seed=seed, init="kmeans++")
    np.testing.assert_array_equal(result.labels.ravel(), expected.labels[inverse])
    np.testing.assert_array_equal(result.centers, expected.centers)
    assert result.core.sse == expected.sse
    assert result.core.n_iter == expected.n_iter and result.core.converged == expected.converged
    assert result.core.warnings == expected.warnings


def test_lab_random_init_still_orders_distinct_lab_rows(monkeypatch):
    # Khởi tạo ngẫu nhiên chọn theo chỉ số dòng phân biệt: vẫn phải sắp Lab như kmeans tổng quát.
    import src.algorithms.kmeans as km

    calls = []
    original = km.unique_rows
    monkeypatch.setattr(km, "unique_rows", lambda data: calls.append(data.shape) or original(data))
    img = np.random.default_rng(3).integers(0, 256, (20, 20, 3), dtype=np.uint8)
    segment_image_kmeans(img, 3, "lab", seed=0, init="random")
    assert calls
