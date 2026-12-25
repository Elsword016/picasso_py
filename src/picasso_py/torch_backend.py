"""Optional PyTorch CPU/CUDA backends for PICASSO blind spectral unmixing.

Provides two GPU-accelerated estimation backends plus chunked GPU matrix
application:

1. **Batched Histogram-MI (``backend="torch"``):**
   Computes the exact quantized Shannon mutual information objective from
   Seo et al. (2022) via zero-sync, all-pairs batched GPU ``scatter_add_``
   joint histograms and a 3-stage coarse-to-fine parallel search over
   ``lambda`` in FP32 on CUDA. Avoids the serial CPU-GPU synchronization
   bottleneck of Nelder-Mead while finding the global minimum of the quantized
   MI landscape across all channel pairs simultaneously.

2. **MINE Neural Backend (``backend="mine"``):**
   Implements Mutual Information Neural Estimation (Belghazi et al., ICML 2018;
   used for GPU spectral unmixing in ``nygctech/PICASSO``) using a batched
   multi-pair statistics MLP trained via the Donsker-Varadhan lower bound on
   GPU mini-batches, with scale-invariant channel standardization and
   non-negativity regularization.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

import numpy as np

from .metrics import (
    BinFactor,
    negativity_ratio,
    pixel_bin,
    resolve_bin_factors,
)
from ._progress import make_progress
from .preprocessing import (
    move_channel_axis_to_first,
    per_channel_norm,
    restore_channel_axis,
)

if TYPE_CHECKING:
    from .core import IterationCallback, UnmixingResult, UpdateMode


_WINDOWS_DLL_HANDLES: list[Any] = []
_WINDOWS_DLL_PATHS_ADDED = False


def _ensure_windows_conda_dll_paths() -> None:
    """Register Conda / torch DLL directories on Windows (fixes unactivated Jupyter kernels)."""
    global _WINDOWS_DLL_PATHS_ADDED
    if _WINDOWS_DLL_PATHS_ADDED or sys.platform != "win32":
        return
    _WINDOWS_DLL_PATHS_ADDED = True

    env_root = Path(sys.executable).resolve().parent
    candidates = [
        env_root / "Library" / "bin",
        env_root / "DLLs",
        env_root / "Lib" / "site-packages" / "torch" / "lib",
    ]
    cur_path = os.environ.get("PATH", "")
    path_entries = cur_path.split(os.pathsep) if cur_path else []
    for directory in candidates:
        if directory.is_dir():
            dir_str = str(directory)
            if hasattr(os, "add_dll_directory"):
                try:
                    _WINDOWS_DLL_HANDLES.append(os.add_dll_directory(dir_str))
                except OSError:
                    pass
            if dir_str not in path_entries:
                path_entries.insert(0, dir_str)
    os.environ["PATH"] = os.pathsep.join(path_entries)


def is_torch_available() -> bool:
    """Return ``True`` if PyTorch can be imported."""
    _ensure_windows_conda_dll_paths()
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def is_cuda_available() -> bool:
    """Return ``True`` if PyTorch is installed and a CUDA GPU is available."""
    _ensure_windows_conda_dll_paths()
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _require_torch() -> Any:
    _ensure_windows_conda_dll_paths()
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise ImportError(
                "PyTorch is required for the 'torch' and 'mine' backends. "
                "Install PyTorch (with CUDA if using a GPU) or run with backend='numpy'."
            ) from exc
        raise
    except ImportError as exc:
        raise ImportError(
            f"PyTorch is installed, but failed to load native libraries ({exc}). "
            "On Windows Conda + Jupyter/VS Code kernels, try restarting the kernel and "
            "running `import torch` in Cell 1 before importing numpy/picasso_py, or launch "
            "Jupyter from an activated Conda prompt (`conda activate <env>`)."
        ) from exc
    return torch


def resolve_torch_device(device: str = "auto") -> Any:
    """Resolve ``'auto'`` / ``'cuda'`` / ``'cpu'`` / ``'mps'`` to a ``torch.device``."""
    torch = _require_torch()
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device={device!r}, but torch.cuda.is_available() is False."
        )
    return dev


@dataclass(frozen=True)
class _TorchMIReference:
    """Precomputed quantized target channel stored on the active torch device."""

    indices: Any  # LongTensor (M,) in [0, num_bins - 1]
    num_bins: int
    entropy: float
    num_pixels: int


def _round_half_away_from_zero_torch(values: Any, torch: Any) -> Any:
    """Round floating tensor half-away-from-zero (exact MATLAB semantics)."""
    return torch.where(values >= 0.0, torch.floor(values + 0.5), torch.ceil(values - 0.5))


def _quantize_torch_batched(values: Any, q_n: int, torch: Any) -> Any:
    """Quantize a ``(..., M)`` tensor along the last axis to integer bins in ``[0, 2*q_n]``."""
    max_abs = values.abs().amax(dim=-1, keepdim=True)
    nonzero = max_abs > 0.0
    safe_max = torch.where(nonzero, max_abs, torch.ones_like(max_abs))
    scaled = torch.where(nonzero, (float(q_n) * values) / safe_max, torch.zeros_like(values))
    rounded = _round_half_away_from_zero_torch(scaled, torch)
    limit = 127.0 if q_n <= 127 else float(q_n)
    low_limit = -128.0 if q_n <= 127 else -float(q_n)
    clamped = torch.clamp(rounded, low_limit, limit).to(torch.long)
    return clamped


def _shannon_entropy_batch_torch(counts: Any, total: float, torch: Any, out_dtype: Any) -> Any:
    """Compute base-2 Shannon entropy along axis -1 for batched count histograms."""
    probs = counts.to(out_dtype) / total
    nonzero = probs > 0.0
    safe_p = torch.where(nonzero, probs, torch.ones_like(probs))
    return -(torch.where(nonzero, probs * torch.log2(safe_p), torch.zeros_like(probs))).sum(dim=-1)


def _precompute_mi_ref_torch(u2: Any, q_n: int, torch: Any) -> _TorchMIReference:
    """Precompute dense bin indices and marginal entropy for a 1D tensor on device."""
    n_pixels = int(u2.numel())
    if n_pixels == 0:
        return _TorchMIReference(
            indices=torch.empty(0, dtype=torch.long, device=u2.device),
            num_bins=0,
            entropy=0.0,
            num_pixels=0,
        )
    q2 = _quantize_torch_batched(u2, q_n, torch)
    _, inv2, counts2 = torch.unique(q2, return_inverse=True, return_counts=True)
    entropy2 = float(
        _shannon_entropy_batch_torch(counts2, float(n_pixels), torch, torch.float64).item()
    )
    return _TorchMIReference(
        indices=inv2.to(torch.long),
        num_bins=int(counts2.numel()),
        entropy=entropy2,
        num_pixels=n_pixels,
    )


def _batched_mi_torch(
    candidates: Any,
    ref: _TorchMIReference,
    q_n: int,
    torch: Any,
) -> Any:
    """Evaluate quantized Shannon MI (bits) for ``K`` candidate signals in parallel."""
    k_count, n_pixels = candidates.shape
    device = candidates.device
    if n_pixels == 0 or ref.num_bins <= 1:
        return torch.zeros(k_count, dtype=torch.float64, device=device)

    q1 = _quantize_torch_batched(candidates, q_n, torch)
    min1 = q1.amin(dim=1, keepdim=True)
    idx1 = q1 - min1
    span1 = int(idx1.max().item()) + 1
    k2 = ref.num_bins

    joint_bins = span1 * k2
    max_table_elems = 16_000_000
    k_chunk = max(1, min(k_count, max_table_elems // max(1, joint_bins)))

    mi_out = torch.empty(k_count, dtype=torch.float64, device=device)
    ones_src = torch.ones((k_chunk, n_pixels), dtype=torch.float32, device=device)

    for start in range(0, k_count, k_chunk):
        end = min(start + k_chunk, k_count)
        cur_k = end - start
        idx1_sub = idx1[start:end]
        ones = ones_src[:cur_k]

        m1_counts = torch.zeros((cur_k, span1), dtype=torch.float32, device=device)
        m1_counts.scatter_add_(1, idx1_sub, ones)
        h1 = _shannon_entropy_batch_torch(m1_counts, float(n_pixels), torch, torch.float64)

        joint_idx = idx1_sub * k2 + ref.indices.unsqueeze(0)
        joint_counts = torch.zeros((cur_k, joint_bins), dtype=torch.float32, device=device)
        joint_counts.scatter_add_(1, joint_idx, ones)
        h12 = _shannon_entropy_batch_torch(joint_counts, float(n_pixels), torch, torch.float64)

        mi_out[start:end] = h1 + ref.entropy - h12

    return mi_out


def _precompute_all_channels_gpu(
    v_binned_t: Any,
    q_n: int,
    torch: Any,
) -> tuple[Any, Any, int]:
    """Quantize all ``N`` channels simultaneously on GPU with zero per-channel syncs.

    Returns ``(idx_channels [N, M], entropies [N], num_bins_k2)`` where
    ``idx_channels`` are shifted into ``[0, num_bins_k2 - 1]``.
    """
    n_channels, n_pixels = v_binned_t.shape
    device = v_binned_t.device
    q_all = _quantize_torch_batched(v_binned_t, q_n, torch)
    min_all = q_all.amin(dim=1, keepdim=True)
    idx_all = q_all - min_all
    # Single compact bin count across all N channels (at most 2*q_n + 1).
    span = int(idx_all.max().item()) + 1

    ones = torch.ones((n_channels, n_pixels), dtype=torch.float32, device=device)
    m_counts = torch.zeros((n_channels, span), dtype=torch.float32, device=device)
    m_counts.scatter_add_(1, idx_all, ones)
    entropies = _shannon_entropy_batch_torch(m_counts, float(n_pixels), torch, torch.float32)
    return idx_all, entropies, span


def _batched_all_pairs_mi_gpu(
    candidates: Any,
    src_idx_bins: Any,
    src_entropies: Any,
    k2: int,
    q_n: int,
    torch: Any,
) -> Any:
    """Evaluate quantized MI for ``(P, K, M)`` candidates in parallel on GPU with ZERO syncs.

    Uses fixed bin offset ``+ q_n`` (or ``+ 128`` for ``q_n <= 127``) so bin span
    is known statically without calling ``.max().item()``.
    """
    n_pairs, k_pts, n_pixels = candidates.shape
    device = candidates.device
    total_rows = n_pairs * k_pts

    # Fixed static range: [-q_n, q_n] -> shifted by +q_n into [0, 2*q_n]
    q_limit = min(127, q_n) if q_n <= 127 else q_n
    span1 = 2 * q_limit + 1
    joint_bins = span1 * k2

    # Bound workspace memory to ~64 MB per chunk even for high-multiplex N=20+
    max_table_elems = 16_000_000
    max_cand_elems = 8_000_000
    rows_by_table = max(1, max_table_elems // max(1, joint_bins))
    rows_by_cand = max(1, max_cand_elems // max(1, n_pixels))
    row_chunk = max(1, min(total_rows, rows_by_table, rows_by_cand))

    flat_cands = candidates.reshape(total_rows, n_pixels)
    # Expand source indices & entropies to match (P * K, ...)
    src_bins_exp = src_idx_bins.unsqueeze(1).expand(n_pairs, k_pts, n_pixels).reshape(total_rows, n_pixels)
    src_ent_exp = src_entropies.unsqueeze(1).expand(n_pairs, k_pts).reshape(total_rows)

    mi_flat = torch.empty(total_rows, dtype=torch.float32, device=device)
    ones_buf = torch.ones((row_chunk, n_pixels), dtype=torch.float32, device=device)

    for start in range(0, total_rows, row_chunk):
        end = min(start + row_chunk, total_rows)
        cur = end - start
        c_sub = flat_cands[start:end]
        ones = ones_buf[:cur]

        q1 = _quantize_torch_batched(c_sub, q_n, torch)
        idx1 = torch.clamp(q1 + q_limit, 0, span1 - 1)

        m1_counts = torch.zeros((cur, span1), dtype=torch.float32, device=device)
        m1_counts.scatter_add_(1, idx1, ones)
        h1 = _shannon_entropy_batch_torch(m1_counts, float(n_pixels), torch, torch.float32)

        joint_idx = idx1 * k2 + src_bins_exp[start:end]
        joint_counts = torch.zeros((cur, joint_bins), dtype=torch.float32, device=device)
        joint_counts.scatter_add_(1, joint_idx, ones)
        h12 = _shannon_entropy_batch_torch(joint_counts, float(n_pixels), torch, torch.float32)

        mi_flat[start:end] = h1 + src_ent_exp[start:end] - h12

    return mi_flat.reshape(n_pairs, k_pts)


def _estimate_alpha_matrix_all_pairs_gpu(
    v_binned_t: Any,
    sink_idx_t: Any,
    src_idx_t: Any,
    idx_all: Any,
    entropies_all: Any,
    k2: int,
    *,
    q_n: int,
    alpha_bounds: tuple[float, float],
    negativity_threshold: float,
    negativity_damping: float,
    torch: Any,
    grid_points: tuple[int, int, int] = (65, 33, 33),
    max_cand_elems: int = 8_000_000,
) -> Any:
    """Estimate all ``P`` spillover coefficients ``alpha`` on GPU with bounded VRAM.

    Chunks over pairs *before* materializing the ``(pair_chunk, K, M)`` candidate
    tensor so GPU memory stays bounded (~32-64 MB) even for large channel counts.
    """
    n_channels, n_pixels = v_binned_t.shape
    n_pairs = int(sink_idx_t.numel())
    device = v_binned_t.device
    dtype = v_binned_t.dtype

    alpha_mat = torch.zeros((n_channels, n_channels), dtype=dtype, device=device)
    if n_pairs == 0:
        return alpha_mat

    low, high = float(alpha_bounds[0]), float(alpha_bounds[1])
    max_k = max(grid_points) if grid_points else 1
    pair_chunk = max(1, min(n_pairs, max_cand_elems // max(1, max_k * n_pixels)))

    for p_start in range(0, n_pairs, pair_chunk):
        p_end = min(p_start + pair_chunk, n_pairs)
        cur_p = p_end - p_start
        s_idx = sink_idx_t[p_start:p_end]
        r_idx = src_idx_t[p_start:p_end]

        u1 = v_binned_t[s_idx]          # (cur_p, M)
        u2 = v_binned_t[r_idx]          # (cur_p, M)
        src_bins = idx_all[r_idx]       # (cur_p, M)
        src_ents = entropies_all[r_idx] # (cur_p,)

        denom = torch.sqrt((u1 * u1).sum(dim=1) * (u2 * u2).sum(dim=1))
        valid = (denom > 0.0) & torch.isfinite(denom)

        cur_low = torch.full((cur_p,), low, dtype=dtype, device=device)
        cur_high = torch.full((cur_p,), high, dtype=dtype, device=device)
        best_alpha = torch.zeros(cur_p, dtype=dtype, device=device)

        if low == high:
            best_alpha.fill_(low)
        else:
            for n_pts in grid_points:
                t_grid = torch.linspace(0.0, 1.0, steps=n_pts, dtype=dtype, device=device)
                lambdas = cur_low.unsqueeze(1) + (cur_high - cur_low).unsqueeze(1) * t_grid.unsqueeze(0)
                candidates = u1.unsqueeze(1) - lambdas.unsqueeze(2) * u2.unsqueeze(1)
                mi_vals = _batched_all_pairs_mi_gpu(
                    candidates, src_bins, src_ents, k2, q_n=q_n, torch=torch
                )
                best_idx = mi_vals.argmin(dim=1)
                best_alpha = lambdas.gather(1, best_idx.unsqueeze(1)).squeeze(1)

                step = (cur_high - cur_low) / max(1, n_pts - 1)
                cur_low = torch.clamp(best_alpha - step, min=low)
                cur_high = torch.clamp(best_alpha + step, max=high)

        alpha = torch.where(
            valid,
            torch.clamp(best_alpha, min=low, max=high),
            torch.zeros_like(best_alpha),
        )

        # Vectorized negativity guard for this pair chunk on GPU
        v1_bin = u1 - alpha.unsqueeze(1) * u2
        total_l1 = v1_bin.abs().sum(dim=1)
        neg_l1 = (-torch.clamp(v1_bin, max=0.0)).sum(dim=1)
        neg_ratio = torch.where(
            total_l1 > 0.0,
            neg_l1 / total_l1.clamp_min(1e-12),
            torch.zeros_like(total_l1),
        )
        alpha = torch.where(
            neg_ratio > negativity_threshold,
            alpha * negativity_damping,
            alpha,
        )

        alpha_mat[s_idx, r_idx] = -alpha

    return alpha_mat


def _pairwise_mi_all_channels_gpu(
    v_binned_t: Any,
    idx_all: Any,
    entropies_all: Any,
    k2: int,
    q_n: int,
    torch: Any,
    max_cand_elems: int = 8_000_000,
) -> Any:
    """Compute symmetric ``(N, N)`` pairwise MI matrix on GPU with bounded VRAM."""
    n_channels, n_pixels = v_binned_t.shape
    device = v_binned_t.device
    mi_mat = torch.diag(entropies_all)
    if n_channels < 2:
        return mi_mat

    i_idx, j_idx = torch.triu_indices(n_channels, n_channels, offset=1, device=device)
    n_upper = int(i_idx.numel())
    pair_chunk = max(1, min(n_upper, max_cand_elems // max(1, n_pixels)))

    for start in range(0, n_upper, pair_chunk):
        end = min(start + pair_chunk, n_upper)
        ii = i_idx[start:end]
        jj = j_idx[start:end]
        cands = v_binned_t[ii].unsqueeze(1)  # (cur, 1, M)
        vals = _batched_all_pairs_mi_gpu(
            cands, idx_all[jj], entropies_all[jj], k2, q_n=q_n, torch=torch
        ).squeeze(1)
        mi_mat[ii, jj] = vals
        mi_mat[jj, ii] = vals
    return mi_mat


def _negativity_ratio_vec_torch(v_ch_first: Any, torch: Any) -> Any:
    """Compute per-channel L1 negativity ratio vector ``(C,)`` on GPU."""
    flat = v_ch_first.reshape(v_ch_first.shape[0], -1)
    total_l1 = flat.abs().sum(dim=1)
    neg_l1 = (-torch.clamp(flat, max=0.0)).sum(dim=1)
    return torch.where(total_l1 > 0.0, neg_l1 / total_l1.clamp_min(1e-12), torch.zeros_like(total_l1))


def apply_unmixing_matrix_torch(
    image: np.ndarray,
    unmixing_matrix: np.ndarray,
    *,
    clamp_nonnegative: bool = True,
    channel_axis: int = -1,
    output_dtype: np.dtype | type = np.float32,
    device: str = "auto",
    chunk_voxels: int = 4_194_304,
    verbose: bool = False,
) -> np.ndarray:
    """Apply ``(N, N)`` unmixing matrix to a 2D or 3D array in GPU/CPU chunks."""
    torch = _require_torch()
    dev = resolve_torch_device(device)

    ch_first, norm_axis = move_channel_axis_to_first(
        image, channel_axis=channel_axis, min_channels=2
    )
    n_channels = ch_first.shape[0]
    spatial_shape = ch_first.shape[1:]
    n_voxels = int(np.prod(spatial_shape))

    umm = np.asarray(unmixing_matrix, dtype=np.float64)
    if umm.shape != (n_channels, n_channels):
        raise ValueError(
            f"unmixing_matrix must have shape ({n_channels}, {n_channels}), got {umm.shape}."
        )

    compute_dtype = torch.float32 if (dev.type == "cuda" or np.dtype(output_dtype) == np.float32) else torch.float64
    umm_t = torch.as_tensor(umm, dtype=compute_dtype, device=dev)

    flat_in = np.ascontiguousarray(ch_first).reshape(n_channels, n_voxels)
    flat_out = np.empty((n_channels, n_voxels), dtype=output_dtype)

    n_chunks = (n_voxels + chunk_voxels - 1) // chunk_voxels
    with torch.no_grad(), make_progress(
        n_chunks,
        desc=f"Applying UMM ({dev})",
        enabled=verbose,
        unit="chunk",
    ) as pbar:
        for start in range(0, n_voxels, chunk_voxels):
            end = min(start + chunk_voxels, n_voxels)
            chunk = torch.as_tensor(flat_in[:, start:end], dtype=compute_dtype, device=dev)
            res = umm_t @ chunk
            if clamp_nonnegative:
                res.clamp_(min=0.0)
            flat_out[:, start:end] = res.cpu().numpy().astype(output_dtype, copy=False)
            pbar.update(1)

    return restore_channel_axis(flat_out.reshape(n_channels, *spatial_shape), norm_axis)


def picasso_unmix_torch(
    image: np.ndarray,
    *,
    q_n: int = 100,
    max_iter: int = 200,
    step_size: float = 0.2,
    bin_factor: BinFactor = 16,
    clamp_interval: int | None = 50,
    alpha_bounds: tuple[float, float] = (-0.5, 0.5),
    negativity_threshold: float = 0.9e-3,
    negativity_damping: float = 0.1,
    update_mode: UpdateMode = "simultaneous",
    tol: float | None = None,
    channel_axis: int = -1,
    active_pairs: list[tuple[int, int]],
    track_mi: bool = True,
    output_dtype: np.dtype | type = np.float32,
    callback: IterationCallback | None = None,
    verbose: bool = False,
    device: str = "auto",
    lazy_binning: bool = True,
) -> UnmixingResult:
    """Run zero-sync all-pairs batched PyTorch (CUDA/CPU) histogram-MI PICASSO."""
    from .core import UnmixingLog, UnmixingResult

    torch = _require_torch()
    dev = resolve_torch_device(device)
    # Consumer CUDA GPUs (e.g. RTX 3080) run FP32 at 64x FP64 speed; use FP32 on GPU.
    work_dtype = torch.float32 if dev.type in ("cuda", "mps") else torch.float64

    ch_first, norm_axis = move_channel_axis_to_first(
        image, channel_axis=channel_axis, min_channels=2
    )
    n_channels = ch_first.shape[0]
    spatial_shape = ch_first.shape[1:]
    factors = resolve_bin_factors(spatial_shape, bin_factor, allow_thin_z=True)

    use_lazy = bool(lazy_binning and update_mode == "simultaneous" and callback is None)

    v_host = np.ascontiguousarray(ch_first, dtype=np.float32 if work_dtype == torch.float32 else np.float64)

    sink_idx_t = torch.tensor([p[0] for p in active_pairs], dtype=torch.long, device=dev)
    src_idx_t = torch.tensor([p[1] for p in active_pairs], dtype=torch.long, device=dev)

    with torch.no_grad():
        identity_t = torch.eye(n_channels, dtype=work_dtype, device=dev)
        umm_t = identity_t.clone()
        block_umm_t = identity_t.clone()

        step_matrices_t = torch.zeros((max_iter, n_channels, n_channels), dtype=work_dtype, device=dev)
        max_alpha_t = torch.zeros(max_iter, dtype=work_dtype, device=dev)
        neg_ratios_t = torch.zeros((max_iter, n_channels), dtype=work_dtype, device=dev)
        pairwise_mi_t = (
            torch.zeros((max_iter + 1, n_channels, n_channels), dtype=torch.float32, device=dev)
            if track_mi
            else None
        )

        b_checkpoint_t = torch.as_tensor(
            pixel_bin(v_host, factors).reshape(n_channels, -1),
            dtype=work_dtype,
            device=dev,
        )

        converged = False
        completed_iters = 0
        off_diag_t = ~torch.eye(n_channels, dtype=torch.bool, device=dev)

        with make_progress(
            max_iter,
            desc=f"PICASSO (torch/{dev}, {n_channels}ch)",
            enabled=verbose,
            unit="it",
        ) as pbar:
            for it in range(max_iter):
                if use_lazy:
                    v_binned_t = block_umm_t @ b_checkpoint_t
                else:
                    v_binned_t = torch.as_tensor(
                        pixel_bin(v_host, factors).reshape(n_channels, -1),
                        dtype=work_dtype,
                        device=dev,
                    )

                idx_all, ent_all, k2 = _precompute_all_channels_gpu(v_binned_t, q_n=q_n, torch=torch)

                if pairwise_mi_t is not None:
                    pairwise_mi_t[it] = _pairwise_mi_all_channels_gpu(
                        v_binned_t, idx_all, ent_all, k2, q_n=q_n, torch=torch
                    )

                alpha_mat_t = _estimate_alpha_matrix_all_pairs_gpu(
                    v_binned_t,
                    sink_idx_t,
                    src_idx_t,
                    idx_all,
                    ent_all,
                    k2,
                    q_n=q_n,
                    alpha_bounds=alpha_bounds,
                    negativity_threshold=negativity_threshold,
                    negativity_damping=negativity_damping,
                    torch=torch,
                )

                c_umm_t = identity_t + float(step_size) * alpha_mat_t
                umm_t = c_umm_t @ umm_t
                step_matrices_t[it] = c_umm_t
                cur_max_t = alpha_mat_t.abs().max()
                max_alpha_t[it] = cur_max_t

                is_clamp_step = clamp_interval is not None and (it % clamp_interval == 0)

                if use_lazy:
                    block_umm_t = c_umm_t @ block_umm_t
                    if is_clamp_step:
                        block_np = block_umm_t.cpu().numpy().astype(np.float64)
                        v_host = apply_unmixing_matrix_torch(
                            v_host,
                            block_np,
                            clamp_nonnegative=False,
                            channel_axis=0,
                            output_dtype=v_host.dtype,
                            device=str(dev),
                        )
                        for c in range(n_channels):
                            neg_ratios_t[it, c] = negativity_ratio(v_host[c])
                        np.maximum(v_host, 0.0, out=v_host)
                        block_umm_t = identity_t.clone()
                        b_checkpoint_t = torch.as_tensor(
                            pixel_bin(v_host, factors).reshape(n_channels, -1),
                            dtype=work_dtype,
                            device=dev,
                        )
                    else:
                        v_bin_next = block_umm_t @ b_checkpoint_t
                        neg_ratios_t[it] = _negativity_ratio_vec_torch(v_bin_next, torch)
                else:
                    c_umm_np = c_umm_t.cpu().numpy().astype(np.float64)
                    if update_mode == "simultaneous":
                        v_host = apply_unmixing_matrix_torch(
                            v_host,
                            c_umm_np,
                            clamp_nonnegative=False,
                            channel_axis=0,
                            output_dtype=v_host.dtype,
                            device=str(dev),
                        )
                    else:
                        for i in range(n_channels):
                            acc = np.zeros(spatial_shape, dtype=np.float64)
                            for j in range(n_channels):
                                acc += c_umm_np[i, j] * v_host[j]
                            v_host[i] = acc.astype(v_host.dtype, copy=False)

                    if callback is not None:
                        monitor_image = per_channel_norm(v_host, channel_axis=0)
                        for c in range(n_channels):
                            neg_ratios_t[it, c] = negativity_ratio(monitor_image[c])
                        callback(it, monitor_image, c_umm_np)
                    else:
                        for c in range(n_channels):
                            neg_ratios_t[it, c] = negativity_ratio(v_host[c])

                    if is_clamp_step:
                        np.maximum(v_host, 0.0, out=v_host)

                completed_iters = it + 1

                if verbose:
                    # Update postfix every 5 iterations (and first/last) to avoid extra GPU syncs
                    if it == 0 or (it + 1) % 5 == 0 or (it + 1) == max_iter:
                        postfix: dict[str, Any] = {"max_alpha": float(cur_max_t.item())}
                        if pairwise_mi_t is not None:
                            postfix["MI"] = float(pairwise_mi_t[it][off_diag_t].mean().item())
                        pbar.set_postfix(postfix)
                    pbar.update(1)

                if tol is not None and float(cur_max_t.item()) < tol:
                    converged = True
                    break

        # Final materialization & non-negativity enforcement
        if use_lazy:
            block_np = block_umm_t.cpu().numpy().astype(np.float64)
            v_final = apply_unmixing_matrix_torch(
                v_host,
                block_np,
                clamp_nonnegative=True,
                channel_axis=0,
                output_dtype=output_dtype,
                device=str(dev),
            )
        else:
            np.maximum(v_host, 0.0, out=v_host)
            v_final = v_host.astype(output_dtype, copy=False)

        if pairwise_mi_t is not None:
            final_binned_t = torch.as_tensor(
                pixel_bin(v_final, factors).reshape(n_channels, -1),
                dtype=work_dtype,
                device=dev,
            )
            f_idx, f_ent, f_k2 = _precompute_all_channels_gpu(final_binned_t, q_n=q_n, torch=torch)
            pairwise_mi_t[completed_iters] = _pairwise_mi_all_channels_gpu(
                final_binned_t, f_idx, f_ent, f_k2, q_n=q_n, torch=torch
            )
            pairwise_mi_out: np.ndarray | None = (
                pairwise_mi_t[: completed_iters + 1].cpu().numpy().astype(np.float64)
            )
        else:
            pairwise_mi_out = None

        umm_np = umm_t.cpu().numpy().astype(np.float64)
        step_matrices_np = step_matrices_t[:completed_iters].cpu().numpy().astype(np.float64)
        max_alpha_np = max_alpha_t[:completed_iters].cpu().numpy().astype(np.float64)
        neg_ratios_np = neg_ratios_t[:completed_iters].cpu().numpy().astype(np.float64)

    unmixed = restore_channel_axis(v_final, norm_axis)
    log = UnmixingLog(
        unmixing_matrix=umm_np,
        step_matrices=step_matrices_np,
        max_alpha=max_alpha_np,
        negativity_ratios=neg_ratios_np,
        pairwise_mi=pairwise_mi_out,
        iterations=completed_iters,
        converged=converged,
    )
    return UnmixingResult(unmixed=unmixed, unmixing_matrix=umm_np, log=log)


class _BatchedMINECritic:
    """Lightweight batched MLP statistics network ``T_theta(x, y)`` for ``P`` pairs in parallel."""

    def __init__(self, n_pairs: int, hidden_dim: int, device: Any, torch: Any) -> None:
        nn = torch.nn
        scale1 = 1.0 / np.sqrt(2.0)
        scale2 = 1.0 / np.sqrt(float(hidden_dim))
        self.w1 = nn.Parameter(torch.randn(n_pairs, 2, hidden_dim, device=device) * scale1)
        self.b1 = nn.Parameter(torch.zeros(n_pairs, 1, hidden_dim, device=device))
        self.w2 = nn.Parameter(torch.randn(n_pairs, hidden_dim, hidden_dim, device=device) * scale2)
        self.b2 = nn.Parameter(torch.zeros(n_pairs, 1, hidden_dim, device=device))
        self.w3 = nn.Parameter(torch.randn(n_pairs, hidden_dim, 1, device=device) * scale2)
        self.b3 = nn.Parameter(torch.zeros(n_pairs, 1, 1, device=device))
        self.torch = torch

    def parameters(self) -> list[Any]:
        return [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]

    def forward(self, xy: Any) -> Any:
        """Compute ``T_theta(xy)`` for ``xy`` of shape ``(P, B, 2)`` -> ``(P, B)``."""
        f = self.torch.nn.functional
        h = f.elu(self.torch.bmm(xy, self.w1) + self.b1)
        h = f.elu(self.torch.bmm(h, self.w2) + self.b2)
        out = (self.torch.bmm(h, self.w3) + self.b3).squeeze(-1)
        return 10.0 * self.torch.tanh(out / 10.0)


def estimate_umm_mine(
    samples_cf: np.ndarray,
    active_pairs: list[tuple[int, int]],
    *,
    max_iter: int = 200,
    step_size: float = 0.02,
    alpha_bounds: tuple[float, float] = (-2.0, 2.0),
    negativity_weight: float = 12.0,
    batch_size: int = 8192,
    critic_steps: int = 4,
    critic_lr: float = 3e-3,
    hidden_dim: int = 32,
    ema_decay: float = 0.99,
    seed: int | None = 0,
    device: str = "auto",
    q_n: int = 100,
    track_mi: bool = True,
    mi_eval_interval: int = 10,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Estimate the ``(N, N)`` unmixing matrix using batched PyTorch MINE on GPU/CPU.

    Minimizes the Donsker-Varadhan variational mutual information bound between
    each directed ``(sink, source)`` pair with scale-invariant input
    standardization and continuous L1 non-negativity regularization.
    """
    torch = _require_torch()
    dev = resolve_torch_device(device)

    if seed is not None:
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

    arr = np.asarray(samples_cf, dtype=np.float32)
    n_channels = arr.shape[0]
    flat = arr.reshape(n_channels, -1)
    n_samples = flat.shape[1]

    if not active_pairs:
        ident = np.eye(n_channels, dtype=np.float64)
        return (
            ident,
            np.repeat(ident[None, :, :], max_iter, axis=0),
            np.zeros(max_iter, dtype=np.float64),
            np.zeros((max_iter, n_channels), dtype=np.float64),
            None,
        )

    max_pool = 262_144
    if n_samples > max_pool:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_samples, size=max_pool, replace=False)
        pool_np = flat[:, idx]
    else:
        pool_np = flat

    pool = torch.as_tensor(pool_np, dtype=torch.float32, device=dev)
    pool_size = int(pool.shape[1])
    eff_batch = min(batch_size, pool_size)

    n_pairs = len(active_pairs)
    sink_idx = torch.tensor([p[0] for p in active_pairs], dtype=torch.long, device=dev)
    src_idx = torch.tensor([p[1] for p in active_pairs], dtype=torch.long, device=dev)

    alpha_vec = torch.nn.Parameter(torch.zeros(n_pairs, dtype=torch.float32, device=dev))
    critic = _BatchedMINECritic(n_pairs=n_pairs, hidden_dim=hidden_dim, device=dev, torch=torch)

    opt_critic = torch.optim.Adam(critic.parameters(), lr=critic_lr)
    opt_alpha = torch.optim.Adam([alpha_vec], lr=step_size)

    ema_et = torch.ones(n_pairs, dtype=torch.float32, device=dev)
    identity_t = torch.eye(n_channels, dtype=torch.float32, device=dev)

    step_matrices_t = torch.zeros((max_iter, n_channels, n_channels), dtype=torch.float32, device=dev)
    max_alpha_t = torch.zeros(max_iter, dtype=torch.float32, device=dev)
    neg_ratios_t = torch.zeros((max_iter, n_channels), dtype=torch.float32, device=dev)
    pairwise_mi_t = (
        torch.zeros((max_iter + 1, n_channels, n_channels), dtype=torch.float32, device=dev)
        if track_mi
        else None
    )

    low, high = float(alpha_bounds[0]), float(alpha_bounds[1])

    def _build_umm_tensor(a_vec: Any) -> Any:
        mat = identity_t.clone()
        mat[sink_idx, src_idx] = -a_vec
        return mat

    def _standardize(x: Any) -> Any:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        return (x - mean) / std

    if pairwise_mi_t is not None:
        with torch.no_grad():
            idx0, ent0, k2_0 = _precompute_all_channels_gpu(pool, q_n=q_n, torch=torch)
            last_mi = _pairwise_mi_all_channels_gpu(pool, idx0, ent0, k2_0, q_n=q_n, torch=torch)
            pairwise_mi_t[0] = last_mi

    prev_umm_t = identity_t.clone()
    off_diag_t = ~torch.eye(n_channels, dtype=torch.bool, device=dev)

    with make_progress(
        max_iter,
        desc=f"PICASSO (mine/{dev}, {n_channels}ch)",
        enabled=verbose,
        unit="it",
    ) as pbar:
        for it in range(max_iter):
            for _ in range(critic_steps):
                if eff_batch < pool_size:
                    b_idx = torch.randint(0, pool_size, (eff_batch,), device=dev)
                    x_batch = pool[:, b_idx]
                else:
                    x_batch = pool

                with torch.no_grad():
                    v_batch = _build_umm_tensor(alpha_vec) @ x_batch
                    v_sink = _standardize(v_batch[sink_idx])
                    v_src = _standardize(v_batch[src_idx])
                    perm = torch.randperm(eff_batch, device=dev)
                    xy_joint = torch.stack([v_sink, v_src], dim=-1)
                    xy_marg = torch.stack([v_sink, v_src[:, perm]], dim=-1)

                t_joint = critic.forward(xy_joint)
                t_marg = critic.forward(xy_marg)

                et = torch.exp(t_marg).mean(dim=1)
                with torch.no_grad():
                    ema_et = ema_decay * ema_et + (1.0 - ema_decay) * et.detach()
                loss_critic = -(t_joint.mean(dim=1) - (et / ema_et.clamp_min(1e-6))).mean()

                opt_critic.zero_grad(set_to_none=True)
                loss_critic.backward()
                opt_critic.step()

            if eff_batch < pool_size:
                b_idx = torch.randint(0, pool_size, (eff_batch,), device=dev)
                x_batch = pool[:, b_idx]
            else:
                x_batch = pool

            v_batch = _build_umm_tensor(alpha_vec) @ x_batch
            v_sink_raw = v_batch[sink_idx]
            v_src_det = v_batch[src_idx].detach()

            v_sink_std = _standardize(v_sink_raw)
            v_src_std = _standardize(v_src_det)
            perm = torch.randperm(eff_batch, device=dev)
            xy_joint = torch.stack([v_sink_std, v_src_std], dim=-1)
            xy_marg = torch.stack([v_sink_std, v_src_std[:, perm]], dim=-1)

            t_joint = critic.forward(xy_joint)
            t_marg = critic.forward(xy_marg)
            mi_loss = (t_joint.mean(dim=1) - torch.log(torch.exp(t_marg).mean(dim=1).clamp_min(1e-6))).mean()

            neg_l1 = torch.relu(-v_sink_raw).sum(dim=1) / (v_sink_raw.abs().sum(dim=1).clamp_min(1e-6))
            neg_loss = negativity_weight * torch.relu(neg_l1 - 0.9e-3).mean()

            total_loss = mi_loss + neg_loss
            opt_alpha.zero_grad(set_to_none=True)
            total_loss.backward()
            opt_alpha.step()

            with torch.no_grad():
                alpha_vec.clamp_(low, high)
                cur_umm_t = _build_umm_tensor(alpha_vec)
                delta_t = cur_umm_t - prev_umm_t
                step_matrices_t[it] = identity_t + delta_t
                max_alpha_t[it] = delta_t.abs().max()
                prev_umm_t = cur_umm_t

                v_eval = cur_umm_t @ pool
                neg_ratios_t[it] = _negativity_ratio_vec_torch(v_eval, torch)

                if pairwise_mi_t is not None:
                    if (it + 1) % max(1, mi_eval_interval) == 0 or (it + 1) == max_iter:
                        v_pos = torch.clamp(v_eval, min=0.0)
                        idx_i, ent_i, k2_i = _precompute_all_channels_gpu(v_pos, q_n=q_n, torch=torch)
                        last_mi = _pairwise_mi_all_channels_gpu(v_pos, idx_i, ent_i, k2_i, q_n=q_n, torch=torch)
                    pairwise_mi_t[it + 1] = last_mi

                if verbose:
                    if it == 0 or (it + 1) % 5 == 0 or (it + 1) == max_iter:
                        postfix: dict[str, Any] = {"loss": float(total_loss.item())}
                        if pairwise_mi_t is not None:
                            postfix["MI"] = float(last_mi[off_diag_t].mean().item())
                        pbar.set_postfix(postfix)
                    pbar.update(1)

    with torch.no_grad():
        final_umm = _build_umm_tensor(alpha_vec).cpu().numpy().astype(np.float64)
        step_matrices_np = step_matrices_t.cpu().numpy().astype(np.float64)
        max_alpha_np = max_alpha_t.cpu().numpy().astype(np.float64)
        neg_ratios_np = neg_ratios_t.cpu().numpy().astype(np.float64)
        pairwise_mi_np = (
            pairwise_mi_t.cpu().numpy().astype(np.float64)
            if pairwise_mi_t is not None
            else None
        )
    return final_umm, step_matrices_np, max_alpha_np, neg_ratios_np, pairwise_mi_np


def picasso_unmix_mine(
    image: np.ndarray,
    *,
    q_n: int = 100,
    max_iter: int = 200,
    step_size: float = 0.02,
    bin_factor: BinFactor = 16,
    alpha_bounds: tuple[float, float] = (-0.5, 0.5),
    channel_axis: int = -1,
    active_pairs: list[tuple[int, int]],
    track_mi: bool = True,
    output_dtype: np.dtype | type = np.float32,
    verbose: bool = False,
    device: str = "auto",
    mine_kwargs: dict[str, Any] | None = None,
) -> UnmixingResult:
    """Run PyTorch MINE neural blind spectral unmixing on a 2D or 3D image."""
    from .core import UnmixingLog, UnmixingResult

    ch_first, norm_axis = move_channel_axis_to_first(
        image, channel_axis=channel_axis, min_channels=2
    )
    spatial_shape = ch_first.shape[1:]
    factors = resolve_bin_factors(spatial_shape, bin_factor, allow_thin_z=True)

    binned = pixel_bin(ch_first, factors)

    kwargs = dict(mine_kwargs or {})
    mine_lr = float(kwargs.pop("lr", min(step_size, 0.03)))
    # In MINE, alpha represents the cumulative unmixing coefficient (not a single incremental step),
    # so widen default (-0.5, 0.5) per-step bounds to (-2.0, 2.0) unless overridden in mine_kwargs.
    total_bounds = kwargs.pop(
        "total_alpha_bounds",
        (-2.0, 2.0) if alpha_bounds == (-0.5, 0.5) else alpha_bounds,
    )

    umm, step_matrices, max_alpha_hist, neg_ratios_hist, pairwise_mi_hist = estimate_umm_mine(
        binned,
        active_pairs=active_pairs,
        max_iter=max_iter,
        step_size=mine_lr,
        alpha_bounds=total_bounds,
        device=device,
        q_n=q_n,
        track_mi=track_mi,
        verbose=verbose,
        **kwargs,
    )

    unmixed = apply_unmixing_matrix_torch(
        ch_first,
        umm,
        clamp_nonnegative=True,
        channel_axis=0,
        output_dtype=output_dtype,
        device=device,
    )

    log = UnmixingLog(
        unmixing_matrix=umm,
        step_matrices=step_matrices,
        max_alpha=max_alpha_hist,
        negativity_ratios=neg_ratios_hist,
        pairwise_mi=pairwise_mi_hist,
        iterations=max_iter,
        converged=False,
    )
    return UnmixingResult(
        unmixed=restore_channel_axis(unmixed, norm_axis),
        unmixing_matrix=umm,
        log=log,
    )
