"""Standalone 3-color PICASSO unmixing demo (CPU or GPU).

Runs PICASSO blind spectral unmixing on a 3-channel TIFF file (if provided via
``--input`` or found locally at ``data/3color_data.tif``), or automatically
generates a synthetic 3-color fluorescence microscopy sample when run without
external data so the script works standalone out of the box.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from picasso_py import (
    load_multichannel_tiff,
    picasso_unmix,
    remove_background,
    save_multichannel_tiff,
)
from picasso_py.visualization import plot_convergence, plot_unmixing_comparison


def _generate_synthetic_3color(size: int = 512, seed: int = 42) -> np.ndarray:
    """Create a realistic synthetic 3-channel mixed fluorescence image."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    pure = np.zeros((3, size, size), dtype=np.float32)

    for c in range(3):
        for _ in range(45):
            cy = rng.uniform(16, size - 16)
            cx = rng.uniform(16, size - 16)
            sigma = rng.uniform(6.0, 18.0)
            amp = rng.uniform(0.5, 1.5)
            pure[c] += (
                amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma**2))
            ).astype(np.float32)
        pure[c] = np.where(pure[c] > 0.15, pure[c], 0.0)
        pure[c] /= pure[c].max()

    mixing = np.array(
        [
            [1.00, 0.38, 0.05],
            [0.22, 1.00, 0.35],
            [0.04, 0.25, 1.00],
        ],
        dtype=np.float32,
    )
    mixed = (mixing @ pure.reshape(3, -1)).reshape(3, size, size)
    return np.moveaxis(mixed, 0, -1)


def _find_default_input(repo_root: Path) -> Path | None:
    candidate = repo_root / "data" / "3color_data.tif"
    return candidate if candidate.is_file() else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone 3-color PICASSO unmixing demo.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to a multi-channel TIFF image. Uses synthetic data if omitted and no local demo TIFF exists.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for unmixed TIFF and comparison/convergence plots (default: results/).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy", "torch", "mine"),
        default="auto",
        help="Execution backend (default: auto).",
    )
    parser.add_argument("--device", default="auto", help="PyTorch device (default: auto).")
    parser.add_argument("--max-iter", type=int, default=200, help="Iterations (default: 200).")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    input_tif = args.input if args.input is not None else _find_default_input(repo_root)
    results_dir = args.output_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    if input_tif is not None:
        print(f"Loading multi-channel TIFF: {input_tif}")
        raw = load_multichannel_tiff(input_tif, channel_axis=-1)
        stem = input_tif.stem
        channel_names = [f"Ch {i + 1}" for i in range(raw.shape[-1])]
        bin_factor = 16
    else:
        print("No input TIFF supplied; generating synthetic 512x512 3-color fluorescence dataset...")
        raw = _generate_synthetic_3color(size=512)
        stem = "synthetic_3color"
        channel_names = ["Ch 1 (Fluor A)", "Ch 2 (Fluor B)", "Ch 3 (Fluor C)"]
        bin_factor = 8

    output_tif = results_dir / f"{stem}_unmixed.tif"

    t0 = time.perf_counter()
    source_bg_removed = remove_background(
        raw,
        percentile=0.0,
        normalize_input=True,
        channel_axis=-1,
    )

    result = picasso_unmix(
        source_bg_removed,
        q_n=100,
        max_iter=args.max_iter,
        step_size=0.2 if args.backend != "mine" else 0.02,
        bin_factor=bin_factor,
        update_mode="simultaneous",
        channel_axis=-1,
        track_mi=True,
        backend=args.backend,
        device=args.device,
    )

    save_multichannel_tiff(
        output_tif,
        result.unmixed,
        channel_axis=-1,
        normalize_per_channel=True,
        bit_depth=16,
    )
    elapsed = time.perf_counter() - t0

    fig_cmp = plot_unmixing_comparison(
        source_bg_removed,
        result.unmixed,
        channel_names=channel_names,
        channel_axis=-1,
        save_path=results_dir / f"{stem}_comparison.png",
        show=False,
    )
    plt.close(fig_cmp)

    fig_conv = plot_convergence(
        result.log,
        channel_names=channel_names,
        save_path=results_dir / f"{stem}_convergence.png",
        show=False,
    )
    plt.close(fig_conv)

    print(f"Completed PICASSO unmixing ({args.backend}) in {elapsed:.2f}s")
    print(f"Input shape: {raw.shape} ({raw.dtype})")
    print(f"Output TIFF: {output_tif}")
    print("Estimated unmixing matrix (UMM):")
    print(np.array2string(result.unmixing_matrix, precision=5, suppress_small=True))
    if result.log.pairwise_mi is not None:
        print("\nPairwise MI before unmixing (bits):")
        print(np.array2string(result.log.pairwise_mi[0], precision=4))
        print("\nPairwise MI after unmixing (bits):")
        print(np.array2string(result.log.pairwise_mi[-1], precision=4))


if __name__ == "__main__":
    main()
