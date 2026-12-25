"""Unit tests for picasso_py.io."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from picasso_py.io import (
    load_multichannel_tiff,
    save_multichannel_tiff,
    unmix_tiff,
)


@pytest.mark.parametrize("n_channels", [2, 3, 5])
def test_multipage_tiff_roundtrip_uint16(tmp_path: Path, n_channels: int) -> None:
    rng = np.random.default_rng(11 + n_channels)
    img = rng.uniform(0.0, 1.0, size=(32, 40, n_channels)).astype(np.float32)
    out_file = tmp_path / f"stack_{n_channels}c.tif"

    save_multichannel_tiff(out_file, img, channel_axis=-1, normalize_per_channel=True, bit_depth=16)
    loaded = load_multichannel_tiff(out_file, channel_axis=-1)

    assert loaded.shape == (32, 40, n_channels)
    assert loaded.dtype == np.uint16

    for c in range(n_channels):
        ch = img[:, :, c].astype(np.float64)
        expected = np.floor(65535.0 * (ch / ch.max()) + 0.5).astype(np.uint16)
        np.testing.assert_array_equal(loaded[:, :, c], expected)

    loaded_cf = load_multichannel_tiff(out_file, channel_axis=0)
    np.testing.assert_array_equal(np.moveaxis(loaded_cf, 0, -1), loaded)


def test_save_bit_depths_8_and_32(tmp_path: Path) -> None:
    img = np.linspace(0.0, 1.0, 2 * 16 * 16, dtype=np.float32).reshape(16, 16, 2)

    p8 = tmp_path / "out8.tif"
    save_multichannel_tiff(p8, img, bit_depth=8)
    arr8 = load_multichannel_tiff(p8)
    assert arr8.dtype == np.uint8
    assert arr8.max() == 255

    p32 = tmp_path / "out32.tif"
    save_multichannel_tiff(p32, img, bit_depth=32, normalize_per_channel=False)
    arr32 = load_multichannel_tiff(p32)
    assert arr32.dtype == np.float32
    np.testing.assert_allclose(arr32, img)


def test_load_single_page_rgb_tiff(tmp_path: Path) -> None:
    rgb = np.zeros((20, 24, 3), dtype=np.uint8)
    rgb[:, :, 0] = 10
    rgb[:, :, 1] = 20
    rgb[:, :, 2] = 30
    p = tmp_path / "rgb.tif"
    tifffile.imwrite(p, rgb, photometric="rgb")

    loaded = load_multichannel_tiff(p, channel_axis=-1)
    assert loaded.shape == (20, 24, 3)
    np.testing.assert_array_equal(loaded, rgb)


def test_unmix_tiff_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    yy, xx = np.mgrid[0:64, 0:64]
    c0 = np.exp(-((yy - 20) ** 2 + (xx - 20) ** 2) / 50.0)
    c1 = np.exp(-((yy - 44) ** 2 + (xx - 44) ** 2) / 50.0)
    mixed = np.stack([c0 + 0.3 * c1, c1 + 0.2 * c0], axis=-1)
    mixed = (mixed + 0.01 * rng.random(mixed.shape)).astype(np.float32)

    in_path = tmp_path / "mixed.tif"
    out_path = tmp_path / "unmixed.tif"
    save_multichannel_tiff(in_path, mixed, bit_depth=16)

    res = unmix_tiff(
        in_path,
        out_path,
        bg_percentile=0.0,
        bin_factor=4,
        max_iter=20,
    )
    assert out_path.is_file()
    assert res.unmixed.shape == (64, 64, 2)
    saved = load_multichannel_tiff(out_path)
    assert saved.shape == (64, 64, 2)
    assert saved.dtype == np.uint16
