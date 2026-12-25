"""Unit tests for picasso_py.metrics."""

from __future__ import annotations

import numpy as np
import pytest

from picasso_py.metrics import (
    mutual_information,
    negativity_ratio,
    pairwise_mutual_information,
    pixel_bin,
    quantize_signal,
)


def _matlab_reference_calc_mi_v3(im1: np.ndarray, im2: np.ndarray, q_n: int = 100) -> float:
    """Direct literal translation of MATLAB calcMI_v3 for cross-checking."""
    q1 = quantize_signal(im1, q_n=q_n, saturate_int8=True)
    q2 = quantize_signal(im2, q_n=q_n, saturate_int8=True)

    _, indrow = np.unique(q1, return_inverse=True)
    _, indcol = np.unique(q2, return_inverse=True)

    n_rows = int(indrow.max()) + 1
    n_cols = int(indcol.max()) + 1
    joint_hist = np.zeros((n_rows, n_cols), dtype=np.float64)
    np.add.at(joint_hist, (indrow, indcol), 1.0)

    joint_prob = joint_hist / q1.size
    nz = joint_prob[joint_hist != 0]
    joint_entropy = -np.sum(nz * np.log2(nz))

    h1 = joint_hist.sum(axis=0)
    p1 = h1[h1 != 0]
    p1 = p1 / p1.sum()
    e1 = -np.sum(p1 * np.log2(p1))

    h2 = joint_hist.sum(axis=1)
    p2 = h2[h2 != 0]
    p2 = p2 / p2.sum()
    e2 = -np.sum(p2 * np.log2(p2))

    return float(e1 + e2 - joint_entropy)


def test_pixel_bin_2d_exact_and_cropping() -> None:
    arr = np.arange(1, 26, dtype=np.float64).reshape(5, 5)
    binned = pixel_bin(arr, bin_factor=2)
    # Trailing row/col cropped -> top-left 4x4 divided into 2x2 blocks
    expected = np.array(
        [
            [1 + 2 + 6 + 7, 3 + 4 + 8 + 9],
            [11 + 12 + 16 + 17, 13 + 14 + 18 + 19],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(binned, expected)


def test_pixel_bin_3d_matches_per_channel_2d() -> None:
    rng = np.random.default_rng(42)
    img = rng.random((4, 35, 37))
    binned_3d = pixel_bin(img, bin_factor=4)
    assert binned_3d.shape == (4, 8, 9)
    for c in range(4):
        np.testing.assert_allclose(binned_3d[c], pixel_bin(img[c], bin_factor=4))


def test_pixel_bin_factor_one_and_errors() -> None:
    img = np.ones((4, 4))
    np.testing.assert_array_equal(pixel_bin(img, bin_factor=1), img)

    with pytest.raises(ValueError, match="smaller than"):
        pixel_bin(np.ones((4, 4)), bin_factor=8)
    with pytest.raises(ValueError, match="positive integer"):
        pixel_bin(img, bin_factor=0)
    with pytest.raises(ValueError, match="2D"):
        pixel_bin(np.ones((4,)), bin_factor=2)


def test_quantize_signal_matlab_rounding_and_edge_cases() -> None:
    # Half-away-from-zero ties: peak=2.0, q_n=4 -> values scaled by 2 -> [-3.5, -2.5, -1.5, 0, 1.5, 2.5, 4.0]
    vals = np.array([-1.75, -1.25, -0.75, 0.0, 0.75, 1.25, 2.0])
    q = quantize_signal(vals, q_n=4)
    assert q.dtype == np.int8
    np.testing.assert_array_equal(q, np.array([-4, -3, -2, 0, 2, 3, 4], dtype=np.int8))

    # Zero signal returns all zeros safely
    zeros = quantize_signal(np.zeros((3, 3)), q_n=100)
    np.testing.assert_array_equal(zeros, np.zeros(9, dtype=np.int8))

    # q_n > 127 promotes to int32 unless saturate_int8=True
    hi = quantize_signal(np.array([-1.0, 0.5, 1.0]), q_n=200)
    assert hi.dtype == np.int32
    np.testing.assert_array_equal(hi, np.array([-200, 100, 200], dtype=np.int32))

    hi_sat = quantize_signal(np.array([-1.0, 0.5, 1.0]), q_n=200, saturate_int8=True)
    assert hi_sat.dtype == np.int8
    np.testing.assert_array_equal(hi_sat, np.array([-128, 100, 127], dtype=np.int8))


def test_mutual_information_matches_matlab_reference() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(loc=1.0, scale=2.0, size=(64, 64))
    y = 0.4 * x + rng.normal(loc=0.5, scale=1.5, size=(64, 64))

    mi_fast = mutual_information(x, y, q_n=100)
    mi_ref = _matlab_reference_calc_mi_v3(x, y, q_n=100)
    assert mi_fast == pytest.approx(mi_ref, rel=0.0, abs=1e-12)
    assert mutual_information(y, x, q_n=100) == pytest.approx(mi_fast, abs=1e-12)


def test_mutual_information_independent_and_identical() -> None:
    # Exact independent Cartesian product -> MI == 0
    gx, gy = np.meshgrid(np.arange(1, 17, dtype=np.float64), np.arange(1, 17, dtype=np.float64))
    assert mutual_information(gx, gy, q_n=16) == pytest.approx(0.0, abs=1e-12)

    # Identical uniform 16-level variable -> MI == H == log2(16) == 4 bits
    assert mutual_information(gx, gx, q_n=16) == pytest.approx(4.0, abs=1e-12)

    # Constant / zero signal -> MI == 0
    assert mutual_information(gx, np.zeros_like(gx), q_n=16) == 0.0


def test_pairwise_mutual_information() -> None:
    rng = np.random.default_rng(7)
    c0 = rng.random((32, 32))
    c1 = 0.7 * c0 + 0.3 * rng.random((32, 32))
    c2 = rng.random((32, 32))
    stack = np.stack([c0, c1, c2], axis=0)

    mi_mat = pairwise_mutual_information(stack, q_n=50)
    assert mi_mat.shape == (3, 3)
    np.testing.assert_allclose(mi_mat, mi_mat.T, atol=1e-12)
    assert mi_mat[0, 1] > mi_mat[0, 2]
    for i in range(3):
        for j in range(3):
            assert mi_mat[i, j] == pytest.approx(
                mutual_information(stack[i], stack[j], q_n=50), abs=1e-12
            )


def test_negativity_ratio() -> None:
    assert negativity_ratio(np.array([1.0, 2.0, 3.0])) == 0.0
    assert negativity_ratio(np.array([-1.0, -2.0, -3.0])) == 1.0
    assert negativity_ratio(np.array([-2.0, 2.0])) == pytest.approx(0.5)
    assert negativity_ratio(np.zeros((5, 5))) == 0.0
