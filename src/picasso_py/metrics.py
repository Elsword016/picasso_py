"""Information-theoretic metrics and 2D/3D spatial binning helpers for PICASSO.

Implements exact quantized mutual information (base-2 Shannon MI),
non-overlapping 2D/3D spatial block binning, and negativity-ratio diagnostics
matching Seo et al., *Nature Communications* 13, 2475 (2022).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

BinFactor = int | Sequence[int]


@dataclass(frozen=True)
class MIReference:
    """Precomputed quantized target channel for fast repeated MI evaluation."""

    indices: np.ndarray  # Compact integer bin indices in [0, num_bins - 1]
    num_bins: int
    entropy: float
    num_pixels: int


def resolve_bin_factors(
    spatial_shape: tuple[int, ...],
    bin_factor: BinFactor,
    *,
    allow_thin_z: bool = False,
) -> tuple[int, ...]:
    """Validate and normalize ``bin_factor`` into a per-spatial-axis tuple.

    Parameters
    ----------
    spatial_shape:
        2D ``(H, W)`` or 3D ``(Z, H, W)`` spatial dimensions.
    bin_factor:
        Positive integer or tuple matching ``len(spatial_shape)``.
    allow_thin_z:
        When ``True`` and ``spatial_shape`` is 3D with a scalar ``bin_factor``
        larger than ``Z``, automatically use ``bin_z = 1`` for thin Z-stacks
        while validating ``H`` and ``W`` against ``bin_factor``.
    """
    spatial_ndim = len(spatial_shape)
    if spatial_ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D or 3D spatial shape, got {spatial_shape}."
        )

    if isinstance(bin_factor, (int, np.integer)):
        bf = int(bin_factor)
        if bf < 1:
            raise ValueError(f"bin_factor must be a positive integer, got {bin_factor!r}.")
        if spatial_ndim == 3 and allow_thin_z and spatial_shape[0] < bf:
            factors: tuple[int, ...] = (1, bf, bf)
        else:
            factors = (bf,) * spatial_ndim
    else:
        factors = tuple(int(b) for b in bin_factor)
        if len(factors) != spatial_ndim:
            raise ValueError(
                f"bin_factor tuple length ({len(factors)}) must match spatial "
                f"dimensions ({spatial_ndim}, shape={spatial_shape})."
            )
        if any(b < 1 for b in factors):
            raise ValueError(f"All bin_factor entries must be >= 1, got {factors}.")

    for dim_size, factor in zip(spatial_shape, factors):
        if dim_size < factor:
            raise ValueError(
                f"Image spatial dimensions {spatial_shape} are smaller than "
                f"bin_factor={factors}."
            )
    return factors


def pixel_bin(
    image: np.ndarray,
    bin_factor: BinFactor = 16,
    *,
    has_channel_axis: bool | None = None,
) -> np.ndarray:
    """Downsample 2D or 3D images/volumes by non-overlapping block summation.

    Supports:
    - 2D single channel: ``(H, W)`` with scalar or 2-tuple ``bin_factor``.
    - 2D multi-channel: ``(C, H, W)`` with scalar or 2-tuple ``bin_factor``.
    - 3D single channel: ``(Z, H, W)`` with 3-tuple ``bin_factor`` or
      ``has_channel_axis=False``.
    - 3D multi-channel: ``(C, Z, H, W)`` with scalar or 3-tuple ``bin_factor``.

    Trailing voxels that do not fill a complete block are cropped from the high
    index edges, matching MATLAB ``pixelBin``.
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim not in (2, 3, 4):
        raise ValueError(
            f"pixel_bin expects a 2D, 3D, or 4D array, got shape {arr.shape}."
        )

    if arr.ndim == 2:
        ch_present = False
    elif arr.ndim == 4:
        ch_present = True
    else:
        # arr.ndim == 3: either (C, H, W) or single-channel 3D (Z, H, W)
        if has_channel_axis is not None:
            ch_present = bool(has_channel_axis)
        elif not isinstance(bin_factor, (int, np.integer)) and len(bin_factor) == 3:
            ch_present = False
        else:
            ch_present = True

    spatial_shape = arr.shape[1:] if ch_present else arr.shape
    factors = resolve_bin_factors(spatial_shape, bin_factor)

    if all(f == 1 for f in factors):
        return arr.copy()

    if len(factors) == 2:
        by, bx = factors
        h, w = spatial_shape
        hb, wb = h // by, w // bx
        hc, wc = hb * by, wb * bx
        if not ch_present:
            cropped = arr[:hc, :wc]
            # Sum rows first, then cols to preserve MATLAB summation order.
            return cropped.reshape(hb, by, wb, bx).sum(axis=1).sum(axis=2)
        c = arr.shape[0]
        cropped = arr[:, :hc, :wc]
        return cropped.reshape(c, hb, by, wb, bx).sum(axis=2).sum(axis=3)

    # 3D spatial binning (Z, H, W)
    bz, by, bx = factors
    z, h, w = spatial_shape
    zb, hb, wb = z // bz, h // by, w // bx
    zc, hc, wc = zb * bz, hb * by, wb * bx
    if not ch_present:
        cropped = arr[:zc, :hc, :wc]
        return (
            cropped.reshape(zb, bz, hb, by, wb, bx)
            .sum(axis=1)
            .sum(axis=2)
            .sum(axis=3)
        )
    c = arr.shape[0]
    cropped = arr[:, :zc, :hc, :wc]
    return (
        cropped.reshape(c, zb, bz, hb, by, wb, bx)
        .sum(axis=2)
        .sum(axis=3)
        .sum(axis=4)
    )


def _round_half_away_from_zero(values: np.ndarray) -> np.ndarray:
    """Round floats to nearest integer with ties away from zero (MATLAB semantics)."""
    return np.where(values >= 0.0, np.floor(values + 0.5), np.ceil(values - 0.5))


def quantize_signal(
    values: np.ndarray,
    q_n: int = 100,
    *,
    saturate_int8: bool | None = None,
) -> np.ndarray:
    """Quantize a signal by scaling its peak absolute value to ``q_n``.

    Matches MATLAB ``int8(qN * im / max(abs(im(:))))`` for ``q_n <= 127``
    (round-half-away-from-zero with saturation to ``[-128, 127]``). When
    ``q_n > 127`` and ``saturate_int8`` is not forced to ``True``, returns
    ``int32`` values in ``[-q_n, q_n]`` to avoid silent 8-bit clipping.
    """
    if not isinstance(q_n, (int, np.integer)) or q_n < 1:
        raise ValueError(f"q_n must be a positive integer, got {q_n!r}.")

    use_int8 = (q_n <= 127) if saturate_int8 is None else bool(saturate_int8)
    flat = np.asarray(values, dtype=np.float64).ravel()

    if flat.size == 0:
        return np.empty(0, dtype=np.int8 if use_int8 else np.int32)

    max_abs = float(np.max(np.abs(flat)))
    if max_abs == 0.0 or not np.isfinite(max_abs):
        return np.zeros(flat.size, dtype=np.int8 if use_int8 else np.int32)

    scaled = (float(q_n) * flat) / max_abs
    rounded = _round_half_away_from_zero(scaled)

    if use_int8:
        return np.clip(rounded, -128.0, 127.0).astype(np.int8)
    return np.clip(rounded, -float(q_n), float(q_n)).astype(np.int32)


def _shannon_entropy_from_counts(counts: np.ndarray, total: int) -> float:
    """Compute base-2 Shannon entropy in bits from integer histogram counts."""
    nz = counts[counts > 0]
    if nz.size == 0 or total <= 0:
        return 0.0
    probs = nz.astype(np.float64) / float(total)
    return float(-np.sum(probs * np.log2(probs)))


def precompute_mi_reference(im2: np.ndarray, q_n: int = 100) -> MIReference:
    """Precompute compact bin indices and marginal entropy for a fixed channel."""
    q2 = quantize_signal(im2, q_n=q_n)
    n_pixels = int(q2.size)
    if n_pixels == 0:
        return MIReference(
            indices=np.empty(0, dtype=np.int32),
            num_bins=0,
            entropy=0.0,
            num_pixels=0,
        )

    _, inv2, counts2 = np.unique(q2, return_inverse=True, return_counts=True)
    entropy2 = _shannon_entropy_from_counts(counts2, n_pixels)
    return MIReference(
        indices=inv2.astype(np.int32, copy=False),
        num_bins=int(counts2.size),
        entropy=entropy2,
        num_pixels=n_pixels,
    )


def mutual_information_with_ref(
    im1: np.ndarray,
    ref: MIReference,
    q_n: int = 100,
) -> float:
    """Compute mutual information ``I(im1; im2)`` in bits using a precomputed ``im2``."""
    q1 = quantize_signal(im1, q_n=q_n)
    n_pixels = ref.num_pixels
    if q1.size != n_pixels:
        raise ValueError(
            f"Input arrays must have the same number of elements: "
            f"got {q1.size} and {n_pixels}."
        )
    if n_pixels == 0 or ref.num_bins <= 1:
        return 0.0

    q1_i32 = q1.astype(np.int32, copy=False)
    min1 = int(q1_i32.min())
    idx1 = q1_i32 - min1

    m1_counts = np.bincount(idx1)
    entropy1 = _shannon_entropy_from_counts(m1_counts, n_pixels)

    joint_flat = idx1 * ref.num_bins + ref.indices
    joint_counts = np.bincount(joint_flat)
    joint_entropy = _shannon_entropy_from_counts(joint_counts, n_pixels)

    return float(entropy1 + ref.entropy - joint_entropy)


def mutual_information(im1: np.ndarray, im2: np.ndarray, q_n: int = 100) -> float:
    """Compute quantized mutual information ``I(im1; im2)`` in bits.

    Matches MATLAB ``calcMI_v3(im1, im2, qN)``.
    """
    ref = precompute_mi_reference(im2, q_n=q_n)
    return mutual_information_with_ref(im1, ref, q_n=q_n)


def pairwise_mutual_information(channels: np.ndarray, q_n: int = 100) -> np.ndarray:
    """Compute the symmetric ``(N, N)`` pairwise mutual information matrix in bits."""
    arr = np.asarray(channels, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(
            f"channels must have at least 2 dimensions (N, ...), got shape {arr.shape}."
        )
    n_channels = arr.shape[0]
    flat = arr.reshape(n_channels, -1)
    refs = [precompute_mi_reference(flat[i], q_n=q_n) for i in range(n_channels)]

    mi_matrix = np.zeros((n_channels, n_channels), dtype=np.float64)
    for i in range(n_channels):
        mi_matrix[i, i] = refs[i].entropy
        for j in range(i + 1, n_channels):
            mi_val = mutual_information_with_ref(flat[i], refs[j], q_n=q_n)
            mi_matrix[i, j] = mi_val
            mi_matrix[j, i] = mi_val
    return mi_matrix


def negativity_ratio(values: np.ndarray) -> float:
    """Compute the L1 negativity ratio ``sum(|x[x < 0]|) / sum(|x|)``.

    Matches MATLAB ``checkNegativity(img_in)``, returning ``0.0`` if the input
    is identically zero.
    """
    arr = np.asarray(values, dtype=np.float64)
    total_l1 = float(np.sum(np.abs(arr)))
    if total_l1 == 0.0:
        return 0.0
    neg_sum = float(np.sum(arr, where=(arr < 0.0)))
    return float(abs(neg_sum) / total_l1)
