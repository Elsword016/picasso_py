"""Benchmark CPU NumPy vs. PyTorch CUDA Histogram-MI vs. PyTorch CUDA MINE.

Tests both:
1. A 2D 3-color microscopy image (uses ``--input`` TIFF if provided or found
   locally, otherwise synthesizes a 1024x1024x3 fluorescence dataset).
2. A large synthetic 3D multi-channel volume (6 channels x 64 x 512 x 512, ~402 MB)
   streamed out-of-core from HDF5.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time

import numpy as np

from picasso_py import (
    is_cuda_available,
    is_torch_available,
    load_multichannel_tiff,
    picasso_unmix,
    remove_background,
    unmix_volume,
)


def _mean_offdiag_mi(mi_mat: np.ndarray) -> float:
    n = mi_mat.shape[0]
    return float(mi_mat[~np.eye(n, dtype=bool)].mean())


def _make_synthetic_2d_1024(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    size = 1024
    yy, xx = np.mgrid[0:size, 0:size]
    pure = np.zeros((3, size, size), dtype=np.float32)
    for c in range(3):
        for _ in range(60):
            cy = rng.uniform(24, size - 24)
            cx = rng.uniform(24, size - 24)
            sig = rng.uniform(10.0, 28.0)
            pure[c] += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sig**2)).astype(np.float32)
        pure[c] = np.where(pure[c] > 0.15, pure[c], 0.0)
        pure[c] /= pure[c].max()
    mixing = np.array([[1.0, 0.38, 0.05], [0.22, 1.0, 0.35], [0.05, 0.25, 1.0]], dtype=np.float32)
    return np.moveaxis((mixing @ pure.reshape(3, -1)).reshape(3, size, size), 0, -1)


def _resolve_2d_input(repo_root: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    candidate = repo_root / "data" / "3color_data.tif"
    return candidate if candidate.is_file() else None


def benchmark_2d(repo_root: Path, input_tif: Path | None) -> None:
    tif_path = _resolve_2d_input(repo_root, input_tif)
    if tif_path is not None:
        print(f"=== 1. 2D Benchmark: {tif_path.name} (200 iters) ===")
        raw = load_multichannel_tiff(tif_path)
    else:
        print("=== 1. 2D Benchmark: Synthetic 1024x1024x3 (200 iters) ===")
        raw = _make_synthetic_2d_1024()
    bg = remove_background(raw, percentile=0.0)

    configs = [
        ("numpy (eager)", {"backend": "numpy", "lazy_binning": False, "max_iter": 200}),
        ("numpy (lazy)", {"backend": "numpy", "lazy_binning": True, "max_iter": 200}),
    ]
    if is_cuda_available():
        configs.extend(
            [
                ("torch CUDA (hist-MI)", {"backend": "torch", "device": "cuda", "max_iter": 200}),
                ("torch CUDA (hist-MI, 50it)", {"backend": "torch", "device": "cuda", "max_iter": 50}),
                ("mine CUDA (neural)", {"backend": "mine", "device": "cuda", "max_iter": 200, "step_size": 0.02}),
            ]
        )
        picasso_unmix(bg, max_iter=2, backend="torch", device="cuda")

    ref_unmixed: np.ndarray | None = None
    for name, kwargs in configs:
        t0 = time.perf_counter()
        res = picasso_unmix(bg, **kwargs)
        dt = time.perf_counter() - t0
        mi0 = _mean_offdiag_mi(res.log.pairwise_mi[0])
        mi1 = _mean_offdiag_mi(res.log.pairwise_mi[-1])
        if ref_unmixed is None:
            ref_unmixed = res.unmixed
            r_str = "ref"
        else:
            rs = [
                float(np.corrcoef(res.unmixed[:, :, c].ravel(), ref_unmixed[:, :, c].ravel())[0, 1])
                for c in range(res.unmixed.shape[-1])
            ]
            r_str = f"r={[round(x, 4) for x in rs]}"
        print(f"  {name:28s}: {dt:6.2f}s | off-diag MI {mi0:.4f} -> {mi1:.4f} bits | {r_str}")


def benchmark_3d_streaming() -> None:
    try:
        import h5py
    except ImportError:
        print("\nSkipping 3D HDF5 streaming benchmark (h5py not installed).")
        return

    print("\n=== 2. Large 3D Volume Out-of-Core Streaming (6 x 64 x 512 x 512, ~402 MB) ===")
    rng = np.random.default_rng(42)
    n_c, depth, height, width = 6, 64, 512, 512

    mixing = np.eye(n_c, dtype=np.float32)
    for i in range(n_c):
        if i + 1 < n_c:
            mixing[i, i + 1] = 0.30
        if i - 1 >= 0:
            mixing[i, i - 1] = 0.15

    yy, xx = np.mgrid[0:height, 0:width]
    pure_2d = np.zeros((n_c, height, width), dtype=np.float32)
    for c in range(n_c):
        for _ in range(30):
            cy = rng.uniform(16, height - 16)
            cx = rng.uniform(16, width - 16)
            sig = rng.uniform(8.0, 20.0)
            pure_2d[c] += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sig**2)).astype(np.float32)
        pure_2d[c] = np.where(pure_2d[c] > 0.2, pure_2d[c], 0.0)
        pure_2d[c] /= pure_2d[c].max()

    z_profiles = rng.uniform(0.3, 1.0, size=(n_c, depth)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        in_h5 = Path(tmp) / "large_6c_3d.h5"
        with h5py.File(in_h5, "w") as f:
            ds = f.create_dataset(
                "data",
                shape=(n_c, depth, height, width),
                dtype=np.float32,
                chunks=(1, 16, 256, 256),
            )
            for z0 in range(0, depth, 16):
                z1 = min(z0 + 16, depth)
                pure_slab = pure_2d[:, None, :, :] * z_profiles[:, z0:z1, None, None]
                mixed_slab = (mixing @ pure_slab.reshape(n_c, -1)).reshape(n_c, z1 - z0, height, width)
                ds[:, z0:z1, :, :] = mixed_slab

        runs = [("numpy CPU streaming", "numpy", "cpu")]
        if is_cuda_available():
            runs.append(("torch CUDA streaming", "torch", "cuda"))
            runs.append(("mine CUDA streaming", "mine", "cuda"))

        for label, backend, device in runs:
            out_h5 = Path(tmp) / f"out_{backend}.h5"
            t0 = time.perf_counter()
            res = unmix_volume(
                in_h5,
                out_h5,
                chunk_z=16,
                bin_factor=(4, 16, 16),
                q_n=64,
                max_iter=80,
                step_size=0.2 if backend != "mine" else 0.02,
                backend=backend,
                device=device,
                output_dtype=np.float32,
                compression=None,
            )
            dt = time.perf_counter() - t0
            mi0 = _mean_offdiag_mi(res.log.pairwise_mi[0])
            mi1 = _mean_offdiag_mi(res.log.pairwise_mi[-1])
            print(f"  {label:24s}: {dt:6.2f}s | off-diag MI {mi0:.4f} -> {mi1:.4f} bits")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU vs. CUDA PICASSO backends.")
    parser.add_argument("--input", type=Path, default=None, help="Optional 2D multi-channel TIFF path.")
    args = parser.parse_args()

    print(f"PyTorch installed: {is_torch_available()} | CUDA available: {is_cuda_available()}")
    repo_root = Path(__file__).resolve().parents[1]
    benchmark_2d(repo_root, args.input)
    benchmark_3d_streaming()


if __name__ == "__main__":
    main()
