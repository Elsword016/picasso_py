"""Tests for 3D volumes, exact lazy-binning, and out-of-core HDF5/Imaris/Zarr I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from picasso_py import (
    open_volume,
    picasso_unmix,
    pixel_bin,
    unmix_volume,
)
from picasso_py.cli import main as cli_main
from picasso_py.volumes import _encode_imaris_attr, _zarr_major_version


def _make_synthetic_3d_volume(
    n_channels: int = 3,
    depth: int = 16,
    height: int = 64,
    width: int = 64,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (C, Z, H, W) pure and spectrally mixed synthetic 3D fluorescence volumes."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.mgrid[0:depth, 0:height, 0:width]
    pure = np.zeros((n_channels, depth, height, width), dtype=np.float64)

    for c in range(n_channels):
        for _ in range(20):
            cz = rng.uniform(2, depth - 2)
            cy = rng.uniform(5, height - 5)
            cx = rng.uniform(5, width - 5)
            sz = rng.uniform(1.2, 2.5)
            sxy = rng.uniform(2.5, 5.0)
            amp = rng.uniform(0.5, 1.5)
            pure[c] += amp * np.exp(
                -(
                    ((zz - cz) ** 2) / (2.0 * sz**2)
                    + ((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sxy**2)
                )
            )
        pure[c] = np.where(pure[c] > 0.15, pure[c], 0.0)
        pure[c] /= pure[c].max()

    mixing = np.eye(n_channels, dtype=np.float64)
    for i in range(n_channels):
        if i + 1 < n_channels:
            mixing[i, i + 1] = 0.35
        if i - 1 >= 0:
            mixing[i, i - 1] = 0.20

    mixed = (mixing @ pure.reshape(n_channels, -1)).reshape(n_channels, depth, height, width)
    return pure.astype(np.float32), mixed.astype(np.float32), mixing


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64) - float(a.mean())
    bf = b.ravel().astype(np.float64) - float(b.mean())
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


def test_pixel_bin_3d_single_and_multichannel() -> None:
    arr = np.arange(2 * 4 * 6 * 6, dtype=np.float64).reshape(2, 4, 6, 6)
    binned = pixel_bin(arr, (2, 2, 3))
    assert binned.shape == (2, 2, 3, 2)
    assert binned[0, 0, 0, 0] == pytest.approx(arr[0, 0:2, 0:2, 0:3].sum())

    single = pixel_bin(arr[0], (2, 2, 3))
    np.testing.assert_allclose(single, binned[0])


def test_lazy_binning_matches_eager_exactly_2d_and_3d() -> None:
    pure, mixed_cf, _ = _make_synthetic_3d_volume(3, depth=12, height=48, width=48, seed=7)

    # 3D check across clamp checkpoint (it=0, 10, 20)
    res_lazy = picasso_unmix(
        mixed_cf,
        bin_factor=(2, 2, 2),
        q_n=32,
        max_iter=25,
        clamp_interval=10,
        channel_axis=0,
        lazy_binning=True,
    )
    res_eager = picasso_unmix(
        mixed_cf,
        bin_factor=(2, 2, 2),
        q_n=32,
        max_iter=25,
        clamp_interval=10,
        channel_axis=0,
        lazy_binning=False,
    )
    np.testing.assert_allclose(res_lazy.unmixing_matrix, res_eager.unmixing_matrix, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_lazy.unmixed, res_eager.unmixed, rtol=1e-5, atol=1e-6)

    # 2D slice check
    slice_cl = np.moveaxis(mixed_cf[:, 6, :, :], 0, -1)
    r2_lazy = picasso_unmix(slice_cl, bin_factor=2, q_n=32, max_iter=25, clamp_interval=10, lazy_binning=True)
    r2_eager = picasso_unmix(slice_cl, bin_factor=2, q_n=32, max_iter=25, clamp_interval=10, lazy_binning=False)
    np.testing.assert_allclose(r2_lazy.unmixing_matrix, r2_eager.unmixing_matrix, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r2_lazy.unmixed, r2_eager.unmixed, rtol=1e-5, atol=1e-6)


def test_3d_volume_in_memory_recovery() -> None:
    pure, mixed_cf, _ = _make_synthetic_3d_volume(3, depth=16, height=64, width=64, seed=19)
    res = picasso_unmix(
        mixed_cf,
        bin_factor=(2, 2, 2),
        q_n=32,
        max_iter=80,
        step_size=0.25,
        channel_axis=0,
        backend="numpy",
    )
    assert res.unmixed is not None
    assert res.unmixed.shape == mixed_cf.shape
    for c in range(3):
        assert _pearson_r(res.unmixed[c], pure[c]) > 0.97


def test_hdf5_streaming_unmix_volume(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    pure, mixed_cf, _ = _make_synthetic_3d_volume(3, depth=16, height=64, width=64, seed=29)

    in_h5 = tmp_path / "vol_in.h5"
    out_h5 = tmp_path / "vol_out.h5"
    with h5py.File(in_h5, "w") as f:
        f.create_dataset("raw/volume", data=mixed_cf, chunks=(1, 4, 32, 32))

    res = unmix_volume(
        in_h5,
        out_h5,
        chunk_z=4,
        bin_factor=(2, 2, 2),
        q_n=32,
        max_iter=60,
        step_size=0.25,
        backend="numpy",
        output_dtype=np.float32,
        return_unmixed=False,
    )
    assert res.unmixed is None
    assert out_h5.is_file()

    with open_volume(out_h5) as reader:
        assert reader.shape == mixed_cf.shape
        out_arr = reader.read_slab()
    for c in range(3):
        assert _pearson_r(out_arr[c], pure[c]) > 0.97


def test_imaris_ims_padded_streaming_unmix_and_metadata_preservation(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    pure, mixed_cf, _ = _make_synthetic_3d_volume(3, depth=14, height=60, width=62, seed=37)
    n_c, true_z, true_y, true_x = mixed_cf.shape

    # Create a realistic Imaris .ims file with chunk-boundary padding (16x64x64)
    in_ims = tmp_path / "sample.ims"
    out_ims = tmp_path / "sample_unmixed.ims"
    with h5py.File(in_ims, "w") as f:
        info = f.create_group("DataSetInfo")
        img_info = info.create_group("Image")
        img_info.attrs["X"] = _encode_imaris_attr(str(true_x))
        img_info.attrs["Y"] = _encode_imaris_attr(str(true_y))
        img_info.attrs["Z"] = _encode_imaris_attr(str(true_z))
        img_info.attrs["ExtMax0"] = _encode_imaris_attr("124.0")
        for c in range(n_c):
            ch_info = info.create_group(f"Channel {c}")
            ch_info.attrs["Name"] = _encode_imaris_attr(f"Fluor_{c}")

        tp = f.create_group("DataSet/ResolutionLevel 0/TimePoint 0")
        for c in range(n_c):
            padded = np.zeros((16, 64, 64), dtype=np.uint16)
            scaled = np.floor(65535.0 * (mixed_cf[c] / mixed_cf[c].max()) + 0.5).astype(np.uint16)
            padded[:true_z, :true_y, :true_x] = scaled
            ch_grp = tp.create_group(f"Channel {c}")
            ch_grp.create_dataset("Data", data=padded, chunks=(8, 32, 32))

    # Verify reader accurately strips chunk padding
    with open_volume(in_ims) as reader:
        assert reader.shape == (n_c, true_z, true_y, true_x)

    res = unmix_volume(
        in_ims,
        out_ims,
        chunk_z=4,
        bin_factor=(2, 2, 2),
        q_n=32,
        max_iter=60,
        step_size=0.25,
        backend="numpy",
        output_dtype=np.uint16,
    )
    assert out_ims.is_file()
    assert res.unmixing_matrix.shape == (3, 3)

    # Verify output .ims preserves metadata and recovers pure fluorophores
    with h5py.File(out_ims, "r") as f:
        assert "DataSetInfo/Channel 0" in f
        assert b"".join(f["DataSetInfo/Channel 0"].attrs["Name"]).decode("ascii") == "Fluor_0"
        assert b"".join(f["DataSetInfo/Image"].attrs["ExtMax0"]).decode("ascii") == "124.0"

    with open_volume(out_ims) as reader:
        assert reader.shape == (n_c, true_z, true_y, true_x)
        assert reader.dtype == np.uint16
        out_arr = reader.read_slab()

    for c in range(3):
        assert _pearson_r(out_arr[c], pure[c]) > 0.96


def test_zarr_array_and_ome_group_streaming(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")
    pure, mixed_cf, _ = _make_synthetic_3d_volume(3, depth=16, height=64, width=64, seed=43)

    # Create an OME-Zarr style group with resolution "0" (works in both Zarr v2 and v3)
    in_zarr = tmp_path / "ome_input.zarr"
    out_zarr = tmp_path / "unmixed.zarr"
    if _zarr_major_version(zarr) >= 3:
        grp = zarr.create_group(store=str(in_zarr))
        arr = grp.create_array(name="0", data=mixed_cf, chunks=(1, 4, 32, 32))
        _ = arr
    else:
        grp = zarr.open_group(str(in_zarr), mode="w")
        grp.create_dataset("0", data=mixed_cf, chunks=(1, 4, 32, 32))

    res = unmix_volume(
        in_zarr,
        out_zarr,
        chunk_z=4,
        bin_factor=(2, 2, 2),
        q_n=32,
        max_iter=60,
        step_size=0.25,
        backend="numpy",
        output_dtype=np.float32,
    )
    assert res.unmixing_matrix.shape == (3, 3)

    with open_volume(out_zarr) as reader:
        assert reader.shape == mixed_cf.shape
        out_arr = reader.read_slab()
    for c in range(3):
        assert _pearson_r(out_arr[c], pure[c]) > 0.97


def test_cli_on_hdf5_3d_volume(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    _, mixed_cf, _ = _make_synthetic_3d_volume(3, depth=8, height=32, width=32, seed=51)
    in_h5 = tmp_path / "cli_vol.h5"
    out_h5 = tmp_path / "cli_vol_out.h5"
    with h5py.File(in_h5, "w") as f:
        f.create_dataset("data", data=mixed_cf)

    rc = cli_main(
        [
            str(in_h5),
            "-o",
            str(out_h5),
            "--backend",
            "numpy",
            "--bin-factor",
            "2",
            "--bin-z",
            "2",
            "--chunk-z",
            "4",
            "--max-iter",
            "15",
            "--q-n",
            "32",
            "--bit-depth",
            "32",
        ]
    )
    assert rc == 0
    assert out_h5.is_file()
