"""Multi-channel TIFF I/O and end-to-end file unmixing helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from .core import UnmixingResult, picasso_unmix
from .preprocessing import (
    move_channel_axis_to_first,
    remove_background,
    restore_channel_axis,
)


def load_multichannel_tiff(
    path: str | Path,
    *,
    channel_axis: int = -1,
) -> np.ndarray:
    """Load a multi-channel 2D TIFF stack into a 3D NumPy array.

    Supports both multi-page grayscale TIFF stacks (where each TIFF page is one
    spectral channel, e.g. ``3color_data.tif`` or ImageJ hyperstacks) and
    single-page multi-sample (RGB / planar) TIFFs.

    Parameters
    ----------
    path:
        Path to the input ``.tif`` / ``.tiff`` file.
    channel_axis:
        Desired channel axis in the returned array: ``-1`` for ``(H, W, C)``
        (default, matching MATLAB) or ``0`` for ``(C, H, W)``.

    Returns
    -------
    np.ndarray
        3D array containing all spectral channels.
    """
    filepath = Path(path)
    if not filepath.is_file():
        raise FileNotFoundError(f"Input TIFF file not found: {filepath}")

    with tifffile.TiffFile(filepath) as tif:
        num_pages = len(tif.pages)
        if num_pages == 0:
            raise ValueError(f"TIFF file contains no image pages: {filepath}")

        if num_pages > 1:
            pages = [page.asarray() for page in tif.pages]
            first_shape = pages[0].shape
            if len(first_shape) != 2:
                raise ValueError(
                    f"Expected 2D grayscale pages in multi-page TIFF, "
                    f"got page shape {first_shape}."
                )
            if any(p.shape != first_shape for p in pages):
                raise ValueError(
                    "All pages in a multi-page TIFF must have identical spatial shapes."
                )
            ch_first = np.stack(pages, axis=0)
        else:
            arr = tif.pages[0].asarray()
            if arr.ndim != 3:
                raise ValueError(
                    f"Expected a multi-channel (3D) TIFF image, got shape {arr.shape}."
                )
            axes = tif.series[0].axes.upper() if tif.series else ""
            if len(axes) == 3 and axes[0] in ("C", "S", "I", "Q", "Z"):
                ch_first = arr
            elif len(axes) == 3 and axes[2] in ("C", "S"):
                ch_first = np.moveaxis(arr, 2, 0)
            else:
                # Fallback heuristic: smallest dimension is likely the channel axis.
                ch_first = (
                    arr if arr.shape[0] <= arr.shape[2] else np.moveaxis(arr, 2, 0)
                )

    norm_axis = channel_axis % 3
    return restore_channel_axis(ch_first, norm_axis)


def save_multichannel_tiff(
    path: str | Path,
    image: np.ndarray,
    *,
    channel_axis: int = -1,
    normalize_per_channel: bool = True,
    bit_depth: int = 16,
) -> Path:
    """Save a 3D multi-channel image as a multi-page grayscale TIFF stack.

    With the defaults (``normalize_per_channel=True, bit_depth=16``), matches
    the export behavior of ``three_color_unmixing.m``: each channel is scaled
    by its global maximum, mapped to ``[0, 65535]`` using MATLAB
    round-half-away-from-zero semantics, and written as an individual
    ``minisblack`` uint16 TIFF page readable by ImageJ/Fiji and MATLAB.

    Parameters
    ----------
    path:
        Output ``.tif`` / ``.tiff`` path (parent directories are created).
    image:
        3D multi-channel image.
    channel_axis:
        Axis indexing channels in ``image`` (default ``-1``).
    normalize_per_channel:
        If ``True`` (default), divide each channel by its global maximum before
        scaling to ``bit_depth`` (for integer output) or saving ``float32``.
    bit_depth:
        Output bit depth: ``16`` (``uint16``, default), ``8`` (``uint8``), or
        ``32`` (``float32``).

    Returns
    -------
    Path
        Resolved output file path.
    """
    if bit_depth not in (8, 16, 32):
        raise ValueError(f"bit_depth must be 8, 16, or 32, got {bit_depth!r}.")

    ch_first, _ = move_channel_axis_to_first(image, channel_axis=channel_axis)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tifffile.TiffWriter(out_path) as writer:
        for c in range(ch_first.shape[0]):
            ch = np.asarray(ch_first[c], dtype=np.float64)
            if normalize_per_channel:
                ch_max = float(np.max(ch))
                ch = (ch / ch_max) if ch_max > 0.0 else np.zeros_like(ch)

            if bit_depth == 32:
                page = ch.astype(np.float32)
            elif bit_depth == 16:
                scaled = np.clip(65535.0 * ch, 0.0, 65535.0)
                page = np.floor(scaled + 0.5).astype(np.uint16)
            else:
                scaled = np.clip(255.0 * ch, 0.0, 255.0)
                page = np.floor(scaled + 0.5).astype(np.uint8)

            writer.write(page, photometric="minisblack")

    return out_path


def unmix_tiff(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    bg_percentile: float = 0.0,
    normalize_input: bool = True,
    save_bit_depth: int = 16,
    normalize_output: bool = True,
    **picasso_kwargs: Any,
) -> UnmixingResult:
    """Load a multi-channel TIFF, remove background, run PICASSO, and save.

    Mirrors the full pipeline of ``three_color_unmixing.m`` generalized to
    arbitrary N-channel TIFF stacks.

    Parameters
    ----------
    input_path:
        Path to input multi-channel TIFF file.
    output_path:
        Optional output TIFF path. If ``None``, no file is written.
    bg_percentile:
        Background percentile in ``[0, 100]`` subtracted per channel (default 0.0).
    normalize_input:
        If ``True`` (default), normalize each input channel by its maximum before
        background subtraction.
    save_bit_depth:
        Output TIFF bit depth (``8``, ``16``, or ``32``; default ``16``).
    normalize_output:
        If ``True`` (default), normalize each unmixed channel by its maximum on
        export.
    **picasso_kwargs:
        Additional keyword arguments forwarded to :func:`picasso_unmix`.

    Returns
    -------
    UnmixingResult
        Unmixing result bundle.
    """
    channel_axis = picasso_kwargs.get("channel_axis", -1)
    raw = load_multichannel_tiff(input_path, channel_axis=channel_axis)
    preprocessed = remove_background(
        raw,
        percentile=bg_percentile,
        normalize_input=normalize_input,
        channel_axis=channel_axis,
    )
    result = picasso_unmix(preprocessed, **picasso_kwargs)

    if output_path is not None:
        save_multichannel_tiff(
            output_path,
            result.unmixed,
            channel_axis=channel_axis,
            normalize_per_channel=normalize_output,
            bit_depth=save_bit_depth,
        )

    return result
