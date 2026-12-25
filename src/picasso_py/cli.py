"""Command-line interface for standalone 2D/3D N-channel PICASSO spectral unmixing."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import time

import numpy as np

from . import __version__
from .core import picasso_unmix, resolve_backend
from .io import load_multichannel_tiff, save_multichannel_tiff
from .preprocessing import remove_background
from .volumes import detect_volume_format, unmix_volume


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``picasso-unmix``."""
    parser = argparse.ArgumentParser(
        prog="picasso-unmix",
        description=(
            "PICASSO blind spectral unmixing for N-channel 2D images and 3D "
            "volumes (TIFF, Zarr, HDF5, Imaris .ims) with optional PyTorch GPU "
            "acceleration (Seo et al., Nature Communications 2022)."
        ),
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to the input multi-channel image or volume (.tif/.zarr/.h5/.hdf5/.ims).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Path to the output unmixed file. Defaults to "
            "<input_stem>_unmixed<suffix> in the input directory."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy", "torch", "mine"),
        default="numpy",
        help=(
            "Compute backend: 'numpy' (default, exact Nelder-Mead CPU), "
            "'torch' (PyTorch CUDA/CPU batched histogram-MI), 'mine' "
            "(PyTorch CUDA/CPU neural MINE), or 'auto' (CUDA torch if available)."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device when using torch/mine/auto backend (e.g. 'auto', 'cuda', 'cpu').",
    )
    parser.add_argument(
        "--bg-percentile",
        type=float,
        default=0.0,
        help="Per-channel background percentile (0-100) to subtract (default: 0.0).",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=0.2,
        help="Progressive unmixing step size gamma (default: 0.2).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=200,
        help="Maximum number of unmixing iterations (default: 200).",
    )
    parser.add_argument(
        "--bin-factor",
        type=int,
        default=16,
        help="Spatial XY pixel binning factor for MI estimation (default: 16).",
    )
    parser.add_argument(
        "--bin-z",
        type=int,
        default=None,
        help="Optional Z-axis binning factor for 3D volumes (default: same as --bin-factor or 1 for thin stacks).",
    )
    parser.add_argument(
        "--q-n",
        type=int,
        default=100,
        help="Number of positive quantization levels for MI (default: 100).",
    )
    parser.add_argument(
        "--clamp-interval",
        type=int,
        default=50,
        help=(
            "Periodic non-negativity clamping interval in iterations; "
            "set to 0 to disable periodic clamping (default: 50)."
        ),
    )
    parser.add_argument(
        "--update-mode",
        choices=("simultaneous", "sequential"),
        default="simultaneous",
        help=(
            "Channel update rule: 'simultaneous' (default, matches Seo et al. "
            "2022) or 'sequential' (reproduces MATLAB PICASSO_3C.m loop)."
        ),
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=None,
        help="Optional early-stopping tolerance on max(|alpha|).",
    )
    parser.add_argument(
        "--bit-depth",
        type=int,
        choices=(8, 16, 32),
        default=16,
        help="Output bit depth (default: 16 for uint16; 32 for float32).",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset/array path inside HDF5 or Zarr group containers.",
    )
    parser.add_argument(
        "--resolution-level",
        type=int,
        default=0,
        help="Imaris (.ims) resolution pyramid level (default: 0, full resolution).",
    )
    parser.add_argument(
        "--timepoint",
        type=int,
        default=0,
        help="Imaris (.ims) timepoint index (default: 0).",
    )
    parser.add_argument(
        "--chunk-z",
        type=int,
        default=16,
        help="Z-slab thickness for out-of-core streaming on 3D volumes (default: 16).",
    )
    parser.add_argument(
        "--channel-axis",
        type=int,
        default=None,
        help="Channel axis index for HDF5/Zarr inputs (default: 0 for HDF5/Zarr, -1 for 2D TIFF).",
    )
    parser.add_argument(
        "--save-matrix",
        type=Path,
        default=None,
        help="Optional path (.csv or .npy) to save the estimated N x N unmixing matrix.",
    )
    parser.add_argument(
        "--save-comparison",
        type=Path,
        default=None,
        help="Optional path (.png/.pdf) to save a before/after visual comparison figure (2D TIFF).",
    )
    parser.add_argument(
        "--save-convergence",
        type=Path,
        default=None,
        help="Optional path (.png/.pdf) to save convergence diagnostics plots.",
    )
    parser.add_argument(
        "--channel-names",
        nargs="+",
        default=None,
        help="Optional channel names used in saved figures.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show live progress bars and detailed status output.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress bars.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path: Path = args.input
    output_path: Path = (
        args.output
        if args.output is not None
        else input_path.with_name(f"{input_path.stem}_unmixed{input_path.suffix}")
    )
    clamp_interval = None if args.clamp_interval <= 0 else args.clamp_interval
    show_progress = not args.quiet
    fmt = detect_volume_format(input_path)
    resolved = resolve_backend(args.backend, device=args.device)

    t0 = time.perf_counter()

    if fmt in ("zarr", "hdf5", "ims") or args.bin_z is not None:
        bin_spec = (
            (args.bin_z, args.bin_factor, args.bin_factor)
            if args.bin_z is not None
            else args.bin_factor
        )
        out_dtype = {8: np.uint8, 16: np.uint16, 32: np.float32}[args.bit_depth]
        result = unmix_volume(
            input_path,
            output_path,
            dataset=args.dataset,
            channel_axis=args.channel_axis,
            resolution_level=args.resolution_level,
            timepoint=args.timepoint,
            chunk_z=args.chunk_z,
            bg_percentile=args.bg_percentile,
            normalize_input=True,
            bin_factor=bin_spec,
            q_n=args.q_n,
            max_iter=args.max_iter,
            step_size=args.step_size,
            clamp_interval=clamp_interval,
            update_mode=args.update_mode,
            tol=args.tol,
            backend=args.backend,
            device=args.device,
            output_dtype=out_dtype,
            return_unmixed=False,
            verbose=show_progress,
        )
        n_channels = result.unmixing_matrix.shape[0]
        saved_path = output_path
        preprocessed = None
    else:
        raw = load_multichannel_tiff(input_path, channel_axis=-1)
        preprocessed = remove_background(
            raw,
            percentile=args.bg_percentile,
            normalize_input=True,
            channel_axis=-1,
        )
        result = picasso_unmix(
            preprocessed,
            q_n=args.q_n,
            max_iter=args.max_iter,
            step_size=args.step_size,
            bin_factor=args.bin_factor,
            clamp_interval=clamp_interval,
            update_mode=args.update_mode,
            tol=args.tol,
            channel_axis=-1,
            track_mi=True,
            verbose=show_progress,
            backend=args.backend,
            device=args.device,
        )
        saved_path = save_multichannel_tiff(
            output_path,
            result.unmixed,
            channel_axis=-1,
            normalize_per_channel=True,
            bit_depth=args.bit_depth,
        )
        n_channels = preprocessed.shape[-1]

    elapsed = time.perf_counter() - t0

    if args.save_matrix is not None:
        args.save_matrix.parent.mkdir(parents=True, exist_ok=True)
        if args.save_matrix.suffix.lower() == ".npy":
            np.save(args.save_matrix, result.unmixing_matrix)
        else:
            np.savetxt(args.save_matrix, result.unmixing_matrix, delimiter=",")

    if args.save_comparison is not None or args.save_convergence is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .visualization import plot_convergence, plot_unmixing_comparison

        if args.save_comparison is not None and preprocessed is not None and result.unmixed is not None:
            fig = plot_unmixing_comparison(
                preprocessed,
                result.unmixed,
                channel_names=args.channel_names,
                channel_axis=-1,
                save_path=args.save_comparison,
                show=False,
            )
            plt.close(fig)

        if args.save_convergence is not None:
            fig = plot_convergence(
                result.log,
                channel_names=args.channel_names,
                save_path=args.save_convergence,
                show=False,
            )
            plt.close(fig)

    print(
        f"Unmixed {n_channels}-channel {fmt.upper()} via backend={resolved!r} "
        f"in {result.log.iterations} iterations ({elapsed:.2f}s)."
    )
    print(f"Saved unmixed output to: {saved_path}")
    if result.log.pairwise_mi is not None:
        mi_init = result.log.pairwise_mi[0]
        mi_final = result.log.pairwise_mi[-1]
        off_diag = ~np.eye(n_channels, dtype=bool)
        print(
            f"Mean off-diagonal MI: {mi_init[off_diag].mean():.4f} bits -> "
            f"{mi_final[off_diag].mean():.4f} bits"
        )
    print("Estimated unmixing matrix (UMM):")
    print(np.array2string(result.unmixing_matrix, precision=4, suppress_small=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
