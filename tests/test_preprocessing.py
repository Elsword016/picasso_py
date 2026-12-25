"""Unit tests for picasso_py.preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from picasso_py.preprocessing import (
    matlab_prctile,
    normalize_channels,
    per_channel_norm,
    remove_background,
)


def test_matlab_prctile_hazen_values() -> None:
    # For x = [10, 20, 30, 40], Hazen plotting positions are 12.5%, 37.5%, 62.5%, 87.5%.
    x = np.array([10.0, 20.0, 30.0, 40.0])
    assert matlab_prctile(x, 0.0) == pytest.approx(10.0)
    assert matlab_prctile(x, 12.5) == pytest.approx(10.0)
    assert matlab_prctile(x, 25.0) == pytest.approx(15.0)
    assert matlab_prctile(x, 50.0) == pytest.approx(25.0)
    assert matlab_prctile(x, 75.0) == pytest.approx(35.0)
    assert matlab_prctile(x, 100.0) == pytest.approx(40.0)


def test_normalize_channels_axis_and_zero_channel() -> None:
    img = np.zeros((4, 4, 3), dtype=np.uint16)
    img[:, :, 0] = 200
    img[0, 0, 1] = 500
    # Channel 2 stays all zeros

    norm_last = normalize_channels(img, channel_axis=-1)
    assert norm_last.dtype == np.float32
    assert norm_last[:, :, 0].max() == pytest.approx(1.0)
    assert norm_last[0, 0, 1] == pytest.approx(1.0)
    assert np.all(norm_last[:, :, 2] == 0.0)

    img_first = np.moveaxis(img, -1, 0)
    norm_first = normalize_channels(img_first, channel_axis=0)
    np.testing.assert_array_equal(np.moveaxis(norm_first, 0, -1), norm_last)


def test_remove_background() -> None:
    img = np.stack(
        [
            np.full((8, 8), 10.0, dtype=np.float32) + np.eye(8, dtype=np.float32) * 90.0,
            np.full((8, 8), 20.0, dtype=np.float32) + np.eye(8, dtype=np.float32) * 80.0,
        ],
        axis=-1,
    )
    out = remove_background(img, percentile=0.0, normalize_input=True, channel_axis=-1)
    assert out.dtype == np.float32
    assert out.shape == (8, 8, 2)
    assert out.min() == pytest.approx(0.0)
    assert out[0, 0, 0] == pytest.approx(0.9, abs=1e-6)
    assert out[0, 0, 1] == pytest.approx(0.8, abs=1e-6)


def test_per_channel_norm_matches_matlab_perchnorm() -> None:
    rng = np.random.default_rng(99)
    img = rng.uniform(0.0, 10.0, size=(32, 32, 3)).astype(np.float64)
    normed = per_channel_norm(img, percentile=99.5, channel_axis=-1)
    assert normed.dtype == np.float64

    eps = np.finfo(np.float64).eps
    for c in range(3):
        expected = img[:, :, c] / (matlab_prctile(img[:, :, c], 99.5) + eps)
        np.testing.assert_allclose(normed[:, :, c], expected)

    # Channel-first equivalence
    normed_cf = per_channel_norm(np.moveaxis(img, -1, 0), percentile=99.5, channel_axis=0)
    np.testing.assert_allclose(np.moveaxis(normed_cf, 0, -1), normed)
