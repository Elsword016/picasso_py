"""Optional Matplotlib visualization utilities for PICASSO unmixing results."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .core import UnmixingLog
from .preprocessing import move_channel_axis_to_first, per_channel_norm

# Default false-color palette (RGB triplets in [0, 1]) for up to 12+ channels.
DEFAULT_CHANNEL_COLORS: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.0, 0.0),  # Red
    (0.0, 1.0, 0.0),  # Green
    (0.0, 0.0, 1.0),  # Blue
    (0.0, 1.0, 1.0),  # Cyan
    (1.0, 0.0, 1.0),  # Magenta
    (1.0, 1.0, 0.0),  # Yellow
    (1.0, 0.5, 0.0),  # Orange
    (0.5, 0.0, 1.0),  # Violet
    (0.0, 1.0, 0.5),  # Spring green
    (1.0, 0.0, 0.5),  # Rose
    (0.5, 1.0, 0.0),  # Chartreuse
    (0.0, 0.5, 1.0),  # Azure
)


def _require_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for visualization. "
            "Install it with: pip install 'picasso-py[viz]'"
        ) from exc
    return plt


def _resolve_colors(
    n_channels: int,
    colors: Sequence[tuple[float, float, float]] | None,
) -> list[tuple[float, float, float]]:
    if colors is not None:
        if len(colors) < n_channels:
            raise ValueError(
                f"Provided {len(colors)} colors for {n_channels} channels."
            )
        return [tuple(float(v) for v in colors[i]) for i in range(n_channels)]
    return [
        DEFAULT_CHANNEL_COLORS[i % len(DEFAULT_CHANNEL_COLORS)]
        for i in range(n_channels)
    ]


def make_rgb_composite(
    image: np.ndarray,
    *,
    channel_axis: int = -1,
    colors: Sequence[tuple[float, float, float]] | None = None,
    normalize: bool = True,
    percentile: float = 99.5,
) -> np.ndarray:
    """Build an additive false-color RGB composite ``(H, W, 3)`` in ``[0, 1]``.

    Works for any number of channels ``N >= 1``. For 3 channels, uses standard
    Red / Green / Blue mapping matching the PICASSO instruction guide.
    """
    ch_first, _ = move_channel_axis_to_first(image, channel_axis=channel_axis)
    if normalize:
        ch_first = per_channel_norm(ch_first, percentile=percentile, channel_axis=0)
    ch_clipped = np.clip(ch_first.astype(np.float64, copy=False), 0.0, 1.0)

    n_channels, height, width = ch_clipped.shape
    palette = _resolve_colors(n_channels, colors)

    composite = np.zeros((height, width, 3), dtype=np.float64)
    for c in range(n_channels):
        r, g, b = palette[c]
        ch = ch_clipped[c]
        composite[:, :, 0] += ch * r
        composite[:, :, 1] += ch * g
        composite[:, :, 2] += ch * b

    return np.clip(composite, 0.0, 1.0)


def plot_unmixing_comparison(
    raw: np.ndarray,
    unmixed: np.ndarray,
    *,
    channel_names: Sequence[str] | None = None,
    colors: Sequence[tuple[float, float, float]] | None = None,
    channel_axis: int = -1,
    percentile: float = 99.5,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Plot a 2-row comparison grid (Input Mixed vs Unmixed via PICASSO).

    Displays the additive RGB composite alongside each false-colored individual
    channel, reproducing the figure layout in ``How to use_PICASSO.pdf`` for
    arbitrary N-channel datasets.
    """
    plt = _require_matplotlib()

    raw_cf, _ = move_channel_axis_to_first(raw, channel_axis=channel_axis)
    unm_cf, _ = move_channel_axis_to_first(unmixed, channel_axis=channel_axis)
    if raw_cf.shape != unm_cf.shape:
        raise ValueError(
            f"raw and unmixed must have identical shapes, "
            f"got {raw_cf.shape} and {unm_cf.shape}."
        )

    n_channels = raw_cf.shape[0]
    palette = _resolve_colors(n_channels, colors)
    labels = (
        list(channel_names)
        if channel_names is not None
        else [f"Ch {i + 1}" for i in range(n_channels)]
    )
    if len(labels) != n_channels:
        raise ValueError(
            f"Expected {n_channels} channel_names, got {len(labels)}."
        )

    raw_norm = np.clip(
        per_channel_norm(raw_cf, percentile=percentile, channel_axis=0), 0.0, 1.0
    )
    unm_norm = np.clip(
        per_channel_norm(unm_cf, percentile=percentile, channel_axis=0), 0.0, 1.0
    )

    raw_comp = make_rgb_composite(
        raw_norm, channel_axis=0, colors=palette, normalize=False
    )
    unm_comp = make_rgb_composite(
        unm_norm, channel_axis=0, colors=palette, normalize=False
    )

    n_cols = n_channels + 1
    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(3.2 * n_cols, 6.4),
        squeeze=False,
    )

    row_specs = [
        ("Input mixed image", raw_comp, raw_norm),
        ("Unmixed via PICASSO", unm_comp, unm_norm),
    ]

    for row_idx, (row_title, comp, ch_stack) in enumerate(row_specs):
        ax0 = axes[row_idx, 0]
        ax0.imshow(comp)
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.set_ylabel(row_title, fontsize=11, fontweight="bold")
        if row_idx == 0:
            ax0.set_title("Composite", fontsize=11, fontweight="bold")

        for c in range(n_channels):
            ax = axes[row_idx, c + 1]
            r, g, b = palette[c]
            ch_rgb = np.stack(
                [ch_stack[c] * r, ch_stack[c] * g, ch_stack[c] * b], axis=-1
            )
            ax.imshow(np.clip(ch_rgb, 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(labels[c], fontsize=11, fontweight="bold")

    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_convergence(
    log: UnmixingLog,
    *,
    channel_names: Sequence[str] | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Plot PICASSO convergence diagnostics across iterations.

    Panels:
    1. ``max(|alpha|)`` update magnitude per iteration.
    2. Per-channel L1 negativity ratios.
    3. Off-diagonal pairwise mutual information (bits), if tracked.
    """
    plt = _require_matplotlib()

    n_channels = log.unmixing_matrix.shape[0]
    labels = (
        list(channel_names)
        if channel_names is not None
        else [f"Ch {i + 1}" for i in range(n_channels)]
    )
    iters = np.arange(1, log.iterations + 1)

    has_mi = log.pairwise_mi is not None
    n_panels = 3 if has_mi else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.0 * n_panels, 4.0))

    # Panel 1: max |alpha|
    axes[0].plot(iters, log.max_alpha, linewidth=1.8, color="#1f77b4")
    axes[0].set_title("Max |alpha| per Iteration")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("max(|alpha|)")
    axes[0].grid(True, alpha=0.3)

    # Panel 2: per-channel negativity ratio
    for c in range(n_channels):
        axes[1].plot(iters, log.negativity_ratios[:, c], linewidth=1.5, label=labels[c])
    axes[1].set_title("Per-Channel Negativity Ratio")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Negativity Ratio (L1)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # Panel 3: off-diagonal pairwise mutual information
    if has_mi and log.pairwise_mi is not None:
        mi_iters = np.arange(0, log.iterations + 1)
        for i in range(n_channels):
            for j in range(i + 1, n_channels):
                axes[2].plot(
                    mi_iters,
                    log.pairwise_mi[:, i, j],
                    linewidth=1.5,
                    label=f"{labels[i]} - {labels[j]}",
                )
        axes[2].set_title("Pairwise Mutual Information")
        axes[2].set_xlabel("Iteration")
        axes[2].set_ylabel("Mutual Information (bits)")
        axes[2].legend(fontsize=8)
        axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    return fig
