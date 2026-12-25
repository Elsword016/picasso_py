"""Tests for optional PyTorch CPU/CUDA backends (batched histogram-MI & MINE)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from picasso_py import (
    apply_unmixing_matrix,
    mutual_information,
    open_volume,
    picasso_unmix,
    unmix_volume,
)
from picasso_py.torch_backend import (
    _batched_mi_torch,
    _precompute_mi_ref_torch,
    is_cuda_available,
    is_torch_available,
)
from tests.test_core import _make_synthetic_fluorophores, _pearson_r
from tests.test_volumes import _make_synthetic_3d_volume


def _devices_to_test() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def test_torch_availability_helpers() -> None:
    assert is_torch_available() is True
    assert is_cuda_available() == bool(torch.cuda.is_available())


@pytest.mark.parametrize("device", _devices_to_test())
def test_batched_mi_torch_matches_numpy_exactly(device: str) -> None:
    rng = np.random.default_rng(123)
    u1 = rng.normal(1.0, 2.0, size=4096)
    u2 = 0.5 * u1 + rng.normal(0.5, 1.5, size=4096)
    lambdas = np.linspace(-0.4, 0.4, 9)

    dev = torch.device(device)
    u1_t = torch.as_tensor(u1, dtype=torch.float64, device=dev)
    u2_t = torch.as_tensor(u2, dtype=torch.float64, device=dev)
    lam_t = torch.as_tensor(lambdas, dtype=torch.float64, device=dev)
    ref_t = _precompute_mi_ref_torch(u2_t, q_n=100, torch=torch)

    cands = u1_t.unsqueeze(0) - lam_t.unsqueeze(1) * u2_t.unsqueeze(0)
    mi_gpu = _batched_mi_torch(cands, ref_t, q_n=100, torch=torch).cpu().numpy()

    for idx, lam in enumerate(lambdas):
        mi_cpu = mutual_information(u1 - lam * u2, u2, q_n=100)
        assert mi_gpu[idx] == pytest.approx(mi_cpu, abs=1e-6)


@pytest.mark.parametrize("device", _devices_to_test())
def test_torch_histogram_backend_2d_and_3d(device: str) -> None:
    # 2D 3-channel synthetic recovery
    pure2 = _make_synthetic_fluorophores(3, height=128, width=128, seed=13)
    mixing = np.array([[1.0, 0.35, 0.0], [0.20, 1.0, 0.35], [0.0, 0.20, 1.0]])
    mixed2 = np.moveaxis((mixing @ pure2.reshape(3, -1)).reshape(3, 128, 128), 0, -1).astype(np.float32)

    res2 = picasso_unmix(
        mixed2,
        bin_factor=2,
        q_n=32,
        max_iter=60,
        step_size=0.25,
        backend="torch",
        device=device,
    )
    assert res2.unmixed is not None
    for c in range(3):
        assert _pearson_r(res2.unmixed[:, :, c], pure2[c]) > 0.98

    # 3D 4-channel synthetic recovery
    pure3, mixed3, _ = _make_synthetic_3d_volume(4, depth=16, height=64, width=64, seed=61)
    res3 = picasso_unmix(
        mixed3,
        bin_factor=(2, 2, 2),
        q_n=32,
        max_iter=60,
        step_size=0.25,
        channel_axis=0,
        backend="torch",
        device=device,
    )
    assert res3.unmixed is not None
    for c in range(4):
        assert _pearson_r(res3.unmixed[c], pure3[c]) > 0.97


@pytest.mark.parametrize("device", _devices_to_test())
def test_apply_unmixing_matrix_torch_matches_numpy(device: str) -> None:
    _, mixed3, mixing = _make_synthetic_3d_volume(3, depth=12, height=48, width=48, seed=71)
    umm = np.linalg.inv(mixing)

    out_np = apply_unmixing_matrix(mixed3, umm, channel_axis=0, backend="numpy")
    out_pt = apply_unmixing_matrix(
        mixed3,
        umm,
        channel_axis=0,
        backend="torch",
        device=device,
        chunk_voxels=4096,
    )
    np.testing.assert_allclose(out_pt, out_np, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", _devices_to_test())
def test_mine_neural_backend_recovers_channels(device: str) -> None:
    pure2 = _make_synthetic_fluorophores(3, height=128, width=128, seed=13)
    mixing = np.array([[1.0, 0.35, 0.0], [0.20, 1.0, 0.35], [0.0, 0.20, 1.0]])
    mixed2 = np.moveaxis((mixing @ pure2.reshape(3, -1)).reshape(3, 128, 128), 0, -1).astype(np.float32)

    res = picasso_unmix(
        mixed2,
        bin_factor=2,
        q_n=32,
        max_iter=120,
        step_size=0.02,
        backend="mine",
        device=device,
        mine_kwargs={"seed": 42, "batch_size": 2048, "critic_steps": 4},
    )
    assert res.unmixed is not None
    assert res.log.pairwise_mi is not None
    off = ~np.eye(3, dtype=bool)
    assert res.log.pairwise_mi[-1][off].mean() < 0.5 * res.log.pairwise_mi[0][off].mean()
    for c in range(3):
        corr_before = _pearson_r(mixed2[:, :, c], pure2[c])
        corr_after = _pearson_r(res.unmixed[:, :, c], pure2[c])
        assert corr_after > corr_before
        assert corr_after > 0.94


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_unmix_volume_hdf5_on_cuda(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    pure3, mixed3, _ = _make_synthetic_3d_volume(3, depth=16, height=64, width=64, seed=83)
    in_h5 = tmp_path / "gpu_vol.h5"
    out_h5 = tmp_path / "gpu_vol_out.h5"
    with h5py.File(in_h5, "w") as f:
        f.create_dataset("data", data=mixed3)

    res = unmix_volume(
        in_h5,
        out_h5,
        chunk_z=4,
        bin_factor=(2, 2, 2),
        q_n=32,
        max_iter=50,
        step_size=0.25,
        backend="auto",
        device="cuda",
        output_dtype=np.float32,
    )
    assert res.unmixing_matrix.shape == (3, 3)
    with open_volume(out_h5) as reader:
        out_arr = reader.read_slab()
    for c in range(3):
        assert _pearson_r(out_arr[c], pure3[c]) > 0.97


@pytest.mark.parametrize("device", _devices_to_test())
def test_pair_chunked_gpu_estimation_matches_unchunked(device: str) -> None:
    from picasso_py.torch_backend import (
        _estimate_alpha_matrix_all_pairs_gpu,
        _precompute_all_channels_gpu,
    )

    rng = np.random.default_rng(99)
    n_c, n_pix = 6, 1024
    v = torch.as_tensor(rng.uniform(0.0, 1.0, size=(n_c, n_pix)), dtype=torch.float32, device=device)
    pairs = [(i, j) for i in range(n_c) for j in range(n_c) if i != j]
    s_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
    r_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)

    idx_all, ent_all, k2 = _precompute_all_channels_gpu(v, q_n=32, torch=torch)
    full = _estimate_alpha_matrix_all_pairs_gpu(
        v, s_idx, r_idx, idx_all, ent_all, k2,
        q_n=32, alpha_bounds=(-0.5, 0.5),
        negativity_threshold=0.9e-3, negativity_damping=0.1,
        torch=torch, max_cand_elems=10_000_000,
    )
    chunked = _estimate_alpha_matrix_all_pairs_gpu(
        v, s_idx, r_idx, idx_all, ent_all, k2,
        q_n=32, alpha_bounds=(-0.5, 0.5),
        negativity_threshold=0.9e-3, negativity_damping=0.1,
        torch=torch, max_cand_elems=200_000,  # forces pair_chunk = 3
    )
    torch.testing.assert_close(chunked, full)

