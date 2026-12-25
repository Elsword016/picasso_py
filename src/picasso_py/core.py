"""Core N-channel PICASSO blind spectral unmixing algorithm (2D & 3D).

Implements progressive mutual-information (MI) minimization for blind spectral
unmixing of arbitrary N-channel 2D images ``(H, W, N)`` / ``(N, H, W)`` and
3D volumes ``(Z, H, W, N)`` / ``(N, Z, H, W)``, following Seo et al.,
*Nature Communications* 13, 2475 (2022) (PMC9072354).

Supports three interchangeable execution backends:
- ``backend="numpy"`` (default): Pure NumPy/SciPy Nelder-Mead simplex
  optimization with exact MATLAB parity and lazy-binning checkpoint
  materialization (~40x less full-volume memory traffic).
- ``backend="torch"``: Optional PyTorch CUDA/CPU batched histogram-MI
  coarse-to-fine search + chunked GPU matrix application.
- ``backend="mine"``: Optional PyTorch CUDA/CPU Mutual Information Neural
  Estimation (Belghazi et al., 2018; ``nygctech/PICASSO`` style).
- ``backend="auto"``: Uses ``"torch"`` on CUDA when available, otherwise
  ``"numpy"``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal
import warnings

import numpy as np
from scipy.optimize import minimize

from .metrics import (
    BinFactor,
    MIReference,
    mutual_information_with_ref,
    negativity_ratio,
    pixel_bin,
    precompute_mi_reference,
    resolve_bin_factors,
)
from ._progress import make_progress
from .preprocessing import (
    move_channel_axis_to_first,
    per_channel_norm,
    restore_channel_axis,
)

UpdateMode = Literal["simultaneous", "sequential"]
BackendName = Literal["auto", "numpy", "torch", "mine"]
IterationCallback = Callable[[int, np.ndarray, np.ndarray], None]


@dataclass
class UnmixingLog:
    """Per-iteration diagnostics recorded during PICASSO unmixing."""

    unmixing_matrix: np.ndarray
    step_matrices: np.ndarray
    max_alpha: np.ndarray
    negativity_ratios: np.ndarray
    pairwise_mi: np.ndarray | None
    iterations: int
    converged: bool


@dataclass
class UnmixingResult:
    """Output bundle returned by :func:`picasso_unmix` and :func:`unmix_volume`."""

    unmixed: np.ndarray | None
    unmixing_matrix: np.ndarray
    log: UnmixingLog


def _estimate_alpha_from_binned(
    u1_flat: np.ndarray,
    u2_flat: np.ndarray,
    ref_u2: MIReference,
    *,
    q_n: int = 100,
    alpha_bounds: tuple[float, float] = (-0.5, 0.5),
    negativity_threshold: float = 0.9e-3,
    negativity_damping: float = 0.1,
) -> float:
    """Estimate spillover ``alpha`` minimizing ``I(u1 - alpha * u2; u2)``."""
    norm_sq_1 = float(np.dot(u1_flat, u1_flat))
    norm_sq_2 = float(np.dot(u2_flat, u2_flat))
    denom = float(np.sqrt(norm_sq_1 * norm_sq_2))
    if denom == 0.0 or not np.isfinite(denom):
        return 0.0

    alpha0 = float(np.dot(u1_flat, u2_flat)) / denom
    x0 = np.array([0.1 * alpha0], dtype=np.float64)

    def _objective(lam_arr: np.ndarray) -> float:
        lam = float(lam_arr[0])
        return mutual_information_with_ref(u1_flat - lam * u2_flat, ref_u2, q_n=q_n)

    opt = minimize(
        _objective,
        x0,
        method="Nelder-Mead",
        options={
            "xatol": 1e-4,
            "fatol": 1e-4,
            "maxiter": 200,
            "maxfev": 200,
        },
    )

    alpha = float(np.clip(float(opt.x[0]), alpha_bounds[0], alpha_bounds[1]))

    v1_bin = u1_flat - alpha * u2_flat
    if negativity_ratio(v1_bin) > negativity_threshold:
        alpha *= negativity_damping

    return alpha


def estimate_alpha(
    u1: np.ndarray,
    u2: np.ndarray,
    *,
    bin_factor: BinFactor = 16,
    q_n: int = 100,
    alpha_bounds: tuple[float, float] = (-0.5, 0.5),
    negativity_threshold: float = 0.9e-3,
    negativity_damping: float = 0.1,
    already_binned: bool = False,
) -> float:
    """Estimate the pairwise bleed-through coefficient ``alpha`` from ``u2`` into ``u1``.

    Works for 2D images, 3D volumes, or flattened 1D binned vectors
    (when ``already_binned=True``).
    """
    if alpha_bounds[0] > alpha_bounds[1]:
        raise ValueError(
            f"alpha_bounds must satisfy low <= high, got {alpha_bounds}."
        )

    if already_binned:
        u1_flat = np.asarray(u1, dtype=np.float64).ravel()
        u2_flat = np.asarray(u2, dtype=np.float64).ravel()
    else:
        u1_arr = np.asarray(u1, dtype=np.float64)
        u2_arr = np.asarray(u2, dtype=np.float64)
        u1_flat = pixel_bin(u1_arr, bin_factor=bin_factor, has_channel_axis=False).ravel()
        u2_flat = pixel_bin(u2_arr, bin_factor=bin_factor, has_channel_axis=False).ravel()

    if u1_flat.size != u2_flat.size:
        raise ValueError(
            f"u1 and u2 must have identical sizes after binning: "
            f"got {u1_flat.size} and {u2_flat.size}."
        )

    ref_u2 = precompute_mi_reference(u2_flat, q_n=q_n)
    return _estimate_alpha_from_binned(
        u1_flat,
        u2_flat,
        ref_u2,
        q_n=q_n,
        alpha_bounds=alpha_bounds,
        negativity_threshold=negativity_threshold,
        negativity_damping=negativity_damping,
    )


def _compute_pairwise_mi_from_refs(
    flat_channels: np.ndarray,
    refs: list[MIReference],
    q_n: int,
) -> np.ndarray:
    """Compute symmetric ``(N, N)`` pairwise MI matrix reusing precomputed refs."""
    n_channels = len(refs)
    mi_mat = np.zeros((n_channels, n_channels), dtype=np.float64)
    for i in range(n_channels):
        mi_mat[i, i] = refs[i].entropy
        for j in range(i + 1, n_channels):
            val = mutual_information_with_ref(flat_channels[i], refs[j], q_n=q_n)
            mi_mat[i, j] = val
            mi_mat[j, i] = val
    return mi_mat


def _validate_pairs(
    pairs: Sequence[tuple[int, int]] | None,
    n_channels: int,
) -> list[tuple[int, int]]:
    """Validate and expand directed ``(sink, source)`` channel pairs."""
    if pairs is None:
        return [
            (i, j)
            for i in range(n_channels)
            for j in range(n_channels)
            if i != j
        ]

    validated: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(f"Each channel pair must be a (sink, source) tuple, got {pair!r}.")
        i, j = int(pair[0]), int(pair[1])
        if not (0 <= i < n_channels and 0 <= j < n_channels):
            raise ValueError(
                f"Channel pair ({i}, {j}) out of range for n_channels={n_channels}."
            )
        if i == j:
            raise ValueError(f"Self-pair ({i}, {j}) is not allowed.")
        if (i, j) not in seen:
            seen.add((i, j))
            validated.append((i, j))
    return validated


def resolve_backend(backend: BackendName = "numpy", device: str = "auto") -> Literal["numpy", "torch", "mine"]:
    """Resolve ``backend='auto'`` based on installed PyTorch / CUDA availability."""
    if backend not in ("auto", "numpy", "torch", "mine"):
        raise ValueError(
            f"backend must be 'auto', 'numpy', 'torch', or 'mine', got {backend!r}."
        )
    if backend == "auto":
        from .torch_backend import is_cuda_available, is_torch_available

        if device == "cpu":
            return "numpy"
        if is_cuda_available():
            return "torch"
        if device.startswith("cuda") and is_torch_available():
            return "torch"
        return "numpy"
    return backend


def picasso_unmix(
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
    pairs: Sequence[tuple[int, int]] | None = None,
    track_mi: bool = True,
    output_dtype: np.dtype | type = np.float32,
    callback: IterationCallback | None = None,
    verbose: bool = False,
    progress: bool | None = None,
    backend: BackendName = "numpy",
    device: str = "auto",
    lazy_binning: bool = True,
    mine_kwargs: dict[str, Any] | None = None,
) -> UnmixingResult:
    """Blindly unmix an N-channel 2D image or 3D volume using PICASSO.

    Parameters
    ----------
    image:
        Multi-channel 2D image ``(H, W, N)`` / ``(N, H, W)`` or 3D volume
        ``(Z, H, W, N)`` / ``(N, Z, H, W)`` with ``N >= 2`` channels.
    q_n:
        Number of positive quantization levels for MI estimation (default 100).
    max_iter:
        Maximum number of progressive unmixing iterations (default 200).
    step_size:
        Progressive update step size ``gamma`` (default 0.2).
    bin_factor:
        Spatial block-summation factor(s). Pass an ``int`` (e.g. ``16``) or a
        tuple matching the spatial axes (e.g. ``(1, 16, 16)`` or ``(2, 16, 16)``
        for 3D volumes).
    clamp_interval:
        Enforce non-negativity ``max(v, 0)`` every ``clamp_interval`` iterations
        starting on the first iteration (0-indexed ``it % clamp_interval == 0``,
        matching MATLAB ``mod(it, 50) == 1``). Pass ``None`` to disable periodic
        clamping (final non-negativity clamping is still applied).
    alpha_bounds:
        Clamp range ``(low, high)`` for pairwise ``alpha`` estimates.
    negativity_threshold:
        L1 negativity ratio threshold triggering damping in
        :func:`estimate_alpha` (default ``0.9e-3``).
    negativity_damping:
        Factor applied to ``alpha`` when negativity exceeds threshold
        (default ``0.1``).
    update_mode:
        ``"simultaneous"`` (default, matches Seo et al. 2022) or
        ``"sequential"`` (reproduces MATLAB ``PICASSO_3C.m`` lines 80-82).
    tol:
        Optional early-stopping tolerance on ``max(|alpha_matrix|)``.
    channel_axis:
        Axis indexing spectral channels (default ``-1``).
    pairs:
        Optional subset of directed ``(sink, source)`` channel index pairs.
    track_mi:
        If ``True`` (default), record the ``(N, N)`` pairwise MI history.
    output_dtype:
        Output floating dtype (default ``np.float32``).
    callback:
        Optional per-iteration callback ``(it, monitor_image_ch_first, c_umm)``.
    verbose:
        If ``True``, display a live progress bar with per-iteration
        ``max_alpha`` and off-diagonal mutual information.
    progress:
        Explicitly enable or disable the progress bar (defaults to ``verbose``).
    backend:
        Execution backend: ``"numpy"`` (default, exact Nelder-Mead CPU),
        ``"torch"`` (PyTorch CUDA/CPU batched histogram-MI), ``"mine"``
        (PyTorch CUDA/CPU Mutual Information Neural Estimation), or ``"auto"``
        (selects ``"torch"`` when CUDA is available, else ``"numpy"``).
    device:
        PyTorch device string (``"auto"``, ``"cuda"``, ``"cpu"``, etc.) used
        when ``backend`` is ``"torch"``, ``"mine"``, or ``"auto"``.
    lazy_binning:
        When ``True`` (default) and ``update_mode == "simultaneous"`` with no
        ``callback``, exploits linearity of spatial binning
        (``bin(C @ V) == C @ bin(V)``) to evolve only the binned channels
        between clamp checkpoints, materializing the full volume only at clamp
        checkpoints and the final output. Produces mathematically identical
        ``UMM`` and unmixed output with up to ~40x less full-volume traffic.
    mine_kwargs:
        Optional dict of extra hyperparameters forwarded to the MINE backend
        (``batch_size``, ``critic_steps``, ``critic_lr``, ``hidden_dim``,
        ``negativity_weight``, ``lr``, ``seed``).
    """
    ch_first, norm_axis = move_channel_axis_to_first(
        image, channel_axis=channel_axis, min_channels=2
    )
    n_channels = ch_first.shape[0]
    spatial_shape = ch_first.shape[1:]

    if n_channels > 64:
        warnings.warn(
            f"picasso_unmix detected {n_channels} channels along channel_axis={channel_axis} "
            f"(input shape={np.asarray(image).shape}). PICASSO computes pairwise MI across "
            f"N*(N-1) = {n_channels * (n_channels - 1):,} channel pairs per iteration. "
            f"If this is a channel-first array or a 3D Z-stack whose Z-slices were placed on "
            f"axis {channel_axis}, pass the correct channel_axis or reshape to (Z, H, W, C) / (C, Z, H, W).",
            UserWarning,
            stacklevel=2,
        )

    if not isinstance(q_n, (int, np.integer)) or q_n < 1:
        raise ValueError(f"q_n must be a positive integer, got {q_n!r}.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(f"max_iter must be a positive integer, got {max_iter!r}.")
    if step_size <= 0.0:
        raise ValueError(f"step_size must be positive, got {step_size!r}.")
    factors = resolve_bin_factors(spatial_shape, bin_factor, allow_thin_z=True)
    if clamp_interval is not None and (
        not isinstance(clamp_interval, (int, np.integer)) or clamp_interval < 1
    ):
        raise ValueError(
            f"clamp_interval must be None or a positive integer, got {clamp_interval!r}."
        )
    if alpha_bounds[0] > alpha_bounds[1]:
        raise ValueError(f"alpha_bounds must satisfy low <= high, got {alpha_bounds}.")
    if update_mode not in ("simultaneous", "sequential"):
        raise ValueError(
            f"update_mode must be 'simultaneous' or 'sequential', got {update_mode!r}."
        )
    if tol is not None and tol < 0.0:
        raise ValueError(f"tol must be non-negative or None, got {tol!r}.")

    active_pairs = _validate_pairs(pairs, n_channels)
    resolved_backend = resolve_backend(backend, device=device)
    show_progress = verbose if progress is None else bool(progress)

    if resolved_backend == "torch":
        from .torch_backend import picasso_unmix_torch

        return picasso_unmix_torch(
            image,
            q_n=int(q_n),
            max_iter=int(max_iter),
            step_size=float(step_size),
            bin_factor=factors,
            clamp_interval=clamp_interval,
            alpha_bounds=alpha_bounds,
            negativity_threshold=negativity_threshold,
            negativity_damping=negativity_damping,
            update_mode=update_mode,
            tol=tol,
            channel_axis=channel_axis,
            active_pairs=active_pairs,
            track_mi=track_mi,
            output_dtype=output_dtype,
            callback=callback,
            verbose=show_progress,
            device=device,
            lazy_binning=lazy_binning,
        )

    if resolved_backend == "mine":
        from .torch_backend import picasso_unmix_mine

        return picasso_unmix_mine(
            image,
            q_n=int(q_n),
            max_iter=int(max_iter),
            step_size=float(step_size),
            bin_factor=factors,
            alpha_bounds=alpha_bounds,
            channel_axis=channel_axis,
            active_pairs=active_pairs,
            track_mi=track_mi,
            output_dtype=output_dtype,
            verbose=show_progress,
            device=device,
            mine_kwargs=mine_kwargs,
        )

    # Pure NumPy / SciPy Nelder-Mead backend
    use_lazy = bool(lazy_binning and update_mode == "simultaneous" and callback is None)

    v = np.ascontiguousarray(ch_first, dtype=np.float64)
    umm = np.eye(n_channels, dtype=np.float64)
    identity = np.eye(n_channels, dtype=np.float64)
    block_umm = np.eye(n_channels, dtype=np.float64)

    b_checkpoint = pixel_bin(v, factors).reshape(n_channels, -1) if use_lazy else None

    step_matrices = np.zeros((max_iter, n_channels, n_channels), dtype=np.float64)
    max_alpha_hist = np.zeros(max_iter, dtype=np.float64)
    neg_ratios_hist = np.zeros((max_iter, n_channels), dtype=np.float64)
    pairwise_mi_hist = (
        np.zeros((max_iter + 1, n_channels, n_channels), dtype=np.float64)
        if track_mi
        else None
    )

    converged = False
    completed_iters = 0
    off_diag_mask = ~np.eye(n_channels, dtype=bool)

    with make_progress(
        max_iter,
        desc=f"PICASSO (numpy, {n_channels}ch)",
        enabled=show_progress,
        unit="it",
    ) as pbar:
        for it in range(max_iter):
            if use_lazy and b_checkpoint is not None:
                v_binned_flat = block_umm @ b_checkpoint
            else:
                v_binned_flat = pixel_bin(v, factors).reshape(n_channels, -1)

            refs = [precompute_mi_reference(v_binned_flat[c], q_n=q_n) for c in range(n_channels)]

            if pairwise_mi_hist is not None:
                pairwise_mi_hist[it] = _compute_pairwise_mi_from_refs(
                    v_binned_flat, refs, q_n=q_n
                )

            alpha_matrix = np.zeros((n_channels, n_channels), dtype=np.float64)
            for sink_idx, source_idx in active_pairs:
                alpha = _estimate_alpha_from_binned(
                    v_binned_flat[sink_idx],
                    v_binned_flat[source_idx],
                    refs[source_idx],
                    q_n=q_n,
                    alpha_bounds=alpha_bounds,
                    negativity_threshold=negativity_threshold,
                    negativity_damping=negativity_damping,
                )
                alpha_matrix[sink_idx, source_idx] = -alpha

            c_umm = identity + step_size * alpha_matrix
            umm = c_umm @ umm

            is_clamp_step = clamp_interval is not None and (it % clamp_interval == 0)

            if use_lazy and b_checkpoint is not None:
                block_umm = c_umm @ block_umm
                if is_clamp_step:
                    v = (block_umm @ v.reshape(n_channels, -1)).reshape(n_channels, *spatial_shape)
                    for c in range(n_channels):
                        neg_ratios_hist[it, c] = negativity_ratio(v[c])
                    np.maximum(v, 0.0, out=v)
                    block_umm = identity.copy()
                    b_checkpoint = pixel_bin(v, factors).reshape(n_channels, -1)
                else:
                    v_bin_next = block_umm @ b_checkpoint
                    for c in range(n_channels):
                        neg_ratios_hist[it, c] = negativity_ratio(v_bin_next[c])
            else:
                if update_mode == "simultaneous":
                    v = (c_umm @ v.reshape(n_channels, -1)).reshape(n_channels, *spatial_shape)
                else:
                    for i in range(n_channels):
                        acc = np.zeros(spatial_shape, dtype=np.float64)
                        for j in range(n_channels):
                            acc += c_umm[i, j] * v[j]
                        v[i] = acc

                if callback is not None:
                    monitor_image = per_channel_norm(v, channel_axis=0)
                    for c in range(n_channels):
                        neg_ratios_hist[it, c] = negativity_ratio(monitor_image[c])
                    callback(it, monitor_image, c_umm)
                else:
                    for c in range(n_channels):
                        neg_ratios_hist[it, c] = negativity_ratio(v[c])

                if is_clamp_step:
                    np.maximum(v, 0.0, out=v)

            step_matrices[it] = c_umm
            cur_max_alpha = float(np.max(np.abs(alpha_matrix)))
            max_alpha_hist[it] = cur_max_alpha
            completed_iters = it + 1

            if show_progress:
                postfix: dict[str, Any] = {"max_alpha": cur_max_alpha}
                if pairwise_mi_hist is not None:
                    postfix["MI"] = float(pairwise_mi_hist[it][off_diag_mask].mean())
                pbar.set_postfix(postfix)
                pbar.update(1)

            if tol is not None and cur_max_alpha < tol:
                converged = True
                break

    # Final materialization & non-negativity enforcement
    if use_lazy:
        v = (block_umm @ v.reshape(n_channels, -1)).reshape(n_channels, *spatial_shape)
    np.maximum(v, 0.0, out=v)

    if pairwise_mi_hist is not None:
        final_binned = pixel_bin(v, factors).reshape(n_channels, -1)
        final_refs = [
            precompute_mi_reference(final_binned[c], q_n=q_n) for c in range(n_channels)
        ]
        pairwise_mi_hist[completed_iters] = _compute_pairwise_mi_from_refs(
            final_binned, final_refs, q_n=q_n
        )
        pairwise_mi_out: np.ndarray | None = pairwise_mi_hist[: completed_iters + 1]
    else:
        pairwise_mi_out = None

    unmixed_ch_first = v.astype(output_dtype, copy=False)
    unmixed = restore_channel_axis(unmixed_ch_first, norm_axis)

    log = UnmixingLog(
        unmixing_matrix=umm,
        step_matrices=step_matrices[:completed_iters],
        max_alpha=max_alpha_hist[:completed_iters],
        negativity_ratios=neg_ratios_hist[:completed_iters],
        pairwise_mi=pairwise_mi_out,
        iterations=completed_iters,
        converged=converged,
    )
    return UnmixingResult(unmixed=unmixed, unmixing_matrix=umm, log=log)


def apply_unmixing_matrix(
    image: np.ndarray,
    unmixing_matrix: np.ndarray,
    *,
    clamp_nonnegative: bool = True,
    channel_axis: int = -1,
    output_dtype: np.dtype | type = np.float32,
    backend: Literal["auto", "numpy", "torch"] = "numpy",
    device: str = "auto",
    chunk_voxels: int = 4_194_304,
    verbose: bool = False,
    progress: bool | None = None,
) -> np.ndarray:
    """Apply a pre-estimated ``(N, N)`` unmixing matrix to a 2D image or 3D volume.

    Supports both CPU NumPy and chunked GPU PyTorch execution.
    """
    show_progress = verbose if progress is None else bool(progress)
    resolved = resolve_backend(backend, device=device)
    if resolved == "torch":
        from .torch_backend import apply_unmixing_matrix_torch

        return apply_unmixing_matrix_torch(
            image,
            unmixing_matrix,
            clamp_nonnegative=clamp_nonnegative,
            channel_axis=channel_axis,
            output_dtype=output_dtype,
            device=device,
            chunk_voxels=chunk_voxels,
            verbose=show_progress,
        )

    ch_first, norm_axis = move_channel_axis_to_first(
        image, channel_axis=channel_axis, min_channels=2
    )
    n_channels = ch_first.shape[0]
    spatial_shape = ch_first.shape[1:]
    umm = np.asarray(unmixing_matrix, dtype=np.float64)
    if umm.shape != (n_channels, n_channels):
        raise ValueError(
            f"unmixing_matrix must have shape ({n_channels}, {n_channels}), "
            f"got {umm.shape}."
        )

    n_voxels = int(np.prod(spatial_shape))
    flat_in = np.ascontiguousarray(ch_first).reshape(n_channels, n_voxels)
    flat_out = np.empty((n_channels, n_voxels), dtype=output_dtype)

    n_chunks = (n_voxels + chunk_voxels - 1) // chunk_voxels
    with make_progress(
        n_chunks,
        desc="Applying UMM (numpy)",
        enabled=show_progress,
        unit="chunk",
    ) as pbar:
        for start in range(0, n_voxels, chunk_voxels):
            end = min(start + chunk_voxels, n_voxels)
            chunk = flat_in[:, start:end].astype(np.float64, copy=False)
            res = umm @ chunk
            if clamp_nonnegative:
                np.maximum(res, 0.0, out=res)
            flat_out[:, start:end] = res.astype(output_dtype, copy=False)
            pbar.update(1)

    return restore_channel_axis(flat_out.reshape(n_channels, *spatial_shape), norm_axis)
