"""Preprocessing and channel normalization utilities for 2D & 3D PICASSO.

Ports MATLAB ``perChNorm.m`` and the background-removal / normalization
pipeline from ``three_color_unmixing.m`` with exact Hazen percentile semantics
matching MATLAB's ``prctile``, generalized to both 2D images ``(H, W, C)`` /
``(C, H, W)`` and 3D volumes ``(Z, H, W, C)`` / ``(C, Z, H, W)``.
"""

from __future__ import annotations

import numpy as np

_EPS = float(np.finfo(np.float64).eps)


def move_channel_axis_to_first(
    image: np.ndarray,
    channel_axis: int = -1,
    *,
    min_channels: int = 1,
) -> tuple[np.ndarray, int]:
    """Validate a 3D (2D+C) or 4D (3D+C) multi-channel array and move channels to axis 0."""
    arr = np.asarray(image)
    if arr.ndim not in (3, 4):
        raise ValueError(
            f"Expected a 3D (2D+C) or 4D (3D+C) multi-channel array, "
            f"got shape {arr.shape} (ndim={arr.ndim})."
        )
    if not (-arr.ndim <= channel_axis < arr.ndim):
        raise ValueError(
            f"channel_axis={channel_axis} is out of bounds for array with ndim={arr.ndim}."
        )
    norm_axis = channel_axis % arr.ndim
    ch_first = np.moveaxis(arr, norm_axis, 0)
    if ch_first.shape[0] < min_channels:
        raise ValueError(
            f"Expected at least {min_channels} channel(s) along axis {channel_axis}, "
            f"got {ch_first.shape[0]} (shape={arr.shape})."
        )
    return ch_first, norm_axis


def restore_channel_axis(image_ch_first: np.ndarray, channel_axis: int) -> np.ndarray:
    """Restore an axis-0 channel array back to its original channel axis."""
    return np.moveaxis(image_ch_first, 0, channel_axis)


def matlab_prctile(values: np.ndarray, percentile: float) -> float:
    """Compute a percentile using MATLAB ``prctile`` midpoint (Hazen) interpolation."""
    if not (0.0 <= percentile <= 100.0):
        raise ValueError(f"percentile must be within [0, 100], got {percentile}.")
    return float(np.percentile(values, percentile, method="hazen"))


def normalize_channels(
    image: np.ndarray,
    *,
    channel_axis: int = -1,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Normalize each channel by its global maximum intensity.

    Supports both 2D multi-channel images and 3D multi-channel volumes.
    All-zero channels remain zero without dividing by zero.
    """
    ch_first, norm_axis = move_channel_axis_to_first(image, channel_axis=channel_axis)
    out = np.empty(ch_first.shape, dtype=dtype)
    for c in range(ch_first.shape[0]):
        ch = ch_first[c].astype(dtype, copy=False)
        ch_max = float(np.max(ch))
        if ch_max > 0.0:
            out[c] = ch / np.asarray(ch_max, dtype=dtype)
        else:
            out[c] = 0
    return restore_channel_axis(out, norm_axis)


def remove_background(
    image: np.ndarray,
    *,
    percentile: float = 0.0,
    normalize_input: bool = True,
    channel_axis: int = -1,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Subtract per-channel percentile background and clamp negatives to zero.

    Supports both 2D images ``(H, W, C)`` / ``(C, H, W)`` and 3D volumes
    ``(Z, H, W, C)`` / ``(C, Z, H, W)``.
    """
    if not (0.0 <= percentile <= 100.0):
        raise ValueError(f"percentile must be within [0, 100], got {percentile}.")

    if normalize_input:
        prepared = normalize_channels(image, channel_axis=channel_axis, dtype=dtype)
    else:
        prepared = np.asarray(image, dtype=dtype)

    ch_first, norm_axis = move_channel_axis_to_first(prepared, channel_axis=channel_axis)
    out = np.empty_like(ch_first)
    for c in range(ch_first.shape[0]):
        ch = ch_first[c]
        if percentile == 0.0:
            bg = np.asarray(float(np.min(ch)), dtype=dtype)
        else:
            bg = np.asarray(matlab_prctile(ch, percentile), dtype=dtype)
        out[c] = np.maximum(ch - bg, np.asarray(0.0, dtype=dtype))
    return restore_channel_axis(out, norm_axis)


def per_channel_norm(
    image: np.ndarray,
    *,
    percentile: float = 99.5,
    channel_axis: int = -1,
) -> np.ndarray:
    """Normalize each channel by its high-percentile intensity for display/monitoring.

    Exact port of MATLAB ``perChNorm.m``: divides each channel by
    ``prctile(channel, 99.5) + eps``. Works for both 2D images and 3D volumes.
    """
    if not (0.0 <= percentile <= 100.0):
        raise ValueError(f"percentile must be within [0, 100], got {percentile}.")

    ch_first, norm_axis = move_channel_axis_to_first(image, channel_axis=channel_axis)
    out_dtype = (
        ch_first.dtype
        if np.issubdtype(ch_first.dtype, np.floating)
        else np.float32
    )
    out = np.empty(ch_first.shape, dtype=out_dtype)

    for c in range(ch_first.shape[0]):
        ch = ch_first[c].astype(out_dtype, copy=False)
        norm_factor = matlab_prctile(ch, percentile)
        denom = np.asarray(norm_factor + _EPS, dtype=out_dtype)
        out[c] = ch / denom

    return restore_channel_axis(out, norm_axis)
