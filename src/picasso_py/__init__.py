"""Standalone Python implementation of PICASSO blind spectral unmixing.

Supports arbitrary N-channel 2D images and 3D microscopy volumes across TIFF,
Zarr (v2/v3 & OME-Zarr), HDF5 (.h5/.hdf5), and Imaris (.ims), with pure
NumPy/SciPy CPU execution and optional PyTorch CUDA backends (batched
histogram-MI and MINE neural MI estimation).

Based on Seo et al., *PICASSO allows ultra-multiplexed fluorescence imaging of
spatially overlapping proteins without reference spectra measurements*,
*Nature Communications* 13, 2475 (2022), https://doi.org/10.1038/s41467-022-30168-z.
"""

from __future__ import annotations

__version__ = "0.2.0"

from .core import (
    BackendName,
    UnmixingLog,
    UnmixingResult,
    apply_unmixing_matrix,
    estimate_alpha,
    picasso_unmix,
    resolve_backend,
)
from .io import (
    load_multichannel_tiff,
    save_multichannel_tiff,
    unmix_tiff,
)
from .metrics import (
    mutual_information,
    negativity_ratio,
    pairwise_mutual_information,
    pixel_bin,
    quantize_signal,
)
from .preprocessing import (
    normalize_channels,
    per_channel_norm,
    remove_background,
)
from .torch_backend import (
    is_cuda_available,
    is_torch_available,
)
from .volumes import (
    VolumeReader,
    VolumeWriter,
    create_volume_writer,
    detect_volume_format,
    open_volume,
    unmix_volume,
)

__all__ = [
    "BackendName",
    "UnmixingLog",
    "UnmixingResult",
    "VolumeReader",
    "VolumeWriter",
    "__version__",
    "apply_unmixing_matrix",
    "create_volume_writer",
    "detect_volume_format",
    "estimate_alpha",
    "is_cuda_available",
    "is_torch_available",
    "load_multichannel_tiff",
    "mutual_information",
    "negativity_ratio",
    "normalize_channels",
    "open_volume",
    "pairwise_mutual_information",
    "per_channel_norm",
    "picasso_unmix",
    "pixel_bin",
    "quantize_signal",
    "remove_background",
    "resolve_backend",
    "save_multichannel_tiff",
    "unmix_tiff",
    "unmix_volume",
]
