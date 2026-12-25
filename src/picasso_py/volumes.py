"""Out-of-core 2D/3D volume I/O and streaming PICASSO unmixing.

Supports large microscopy volumes across:
- **Zarr** (``.zarr``, both Zarr v2 and Zarr v3, including OME-Zarr multiscale groups)
- **HDF5** (``.h5``, ``.hdf5``)
- **Imaris** (``.ims``, Bitplane HDF5 hierarchy ``/DataSet/ResolutionLevel <L>/TimePoint <T>/Channel <C>/Data`` with unpadded ``X/Y/Z`` extents and metadata preservation)
- **Multi-page / 3D TIFF** (``.tif``, ``.tiff``)
- In-memory 3D/4D NumPy arrays

Streaming out-of-core unmixing processes Z-slabs of configurable thickness so
volumes far larger than system RAM or GPU VRAM (e.g. 12 GB RTX 3080) can be
unmixed end-to-end with bounded memory.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .core import BackendName, UnmixingResult, apply_unmixing_matrix, picasso_unmix, resolve_backend
from ._progress import make_progress
from .io import load_multichannel_tiff, save_multichannel_tiff
from .metrics import BinFactor, pixel_bin, resolve_bin_factors
from .preprocessing import matlab_prctile, move_channel_axis_to_first


def _require_h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "h5py is required for HDF5 (.h5/.hdf5) and Imaris (.ims) volumes. "
            "Install it with: pip install 'picasso-py[volumes]'"
        ) from exc
    return h5py


def _require_zarr() -> Any:
    try:
        import zarr
    except ImportError as exc:
        raise ImportError(
            "zarr is required for Zarr (.zarr) volumes. "
            "Install it with: pip install 'picasso-py[volumes]'"
        ) from exc
    return zarr


def _zarr_major_version(zarr_mod: Any) -> int:
    ver = getattr(zarr_mod, "__version__", "2.0.0")
    try:
        return int(str(ver).split(".")[0])
    except ValueError:
        return 2


def detect_volume_format(path: str | Path) -> Literal["ims", "hdf5", "zarr", "tiff"]:
    """Infer volume container format from file/directory suffix."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".ims":
        return "ims"
    if suffix in (".h5", ".hdf5", ".he5"):
        return "hdf5"
    if suffix == ".zarr" or (p.is_dir() and ((p / ".zarray").exists() or (p / ".zgroup").exists() or (p / "zarr.json").exists())):
        return "zarr"
    if suffix in (".tif", ".tiff", ".ome"):
        return "tiff"
    raise ValueError(
        f"Unsupported volume format for path {p!s}. "
        f"Expected .tif/.tiff, .zarr, .h5/.hdf5, or .ims."
    )


def _decode_imaris_attr(attrs: Any, key: str) -> str | None:
    """Decode Imaris single-byte ASCII char-array HDF5 attributes."""
    if key not in attrs:
        return None
    val = attrs[key]
    if isinstance(val, bytes):
        return val.decode("ascii", errors="ignore").strip()
    if isinstance(val, str):
        return val.strip()
    arr = np.asarray(val)
    if arr.dtype.kind == "S":
        return b"".join(arr.ravel().tolist()).decode("ascii", errors="ignore").strip()
    if arr.dtype.kind == "U":
        return "".join(arr.ravel().tolist()).strip()
    return str(val).strip()


def _encode_imaris_attr(text: str) -> np.ndarray:
    """Encode a string as an Imaris 1D ASCII ``S1`` attribute array."""
    return np.frombuffer(text.encode("ascii"), dtype="S1")


class VolumeReader(ABC):
    """Abstract chunked reader exposing a unified ``(C, *spatial_shape)`` view."""

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """Shape in channel-first order: ``(C, H, W)`` or ``(C, Z, H, W)``."""

    @property
    @abstractmethod
    def dtype(self) -> np.dtype:
        """Native storage dtype."""

    @property
    def n_channels(self) -> int:
        return int(self.shape[0])

    @property
    def spatial_shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.shape[1:])

    @property
    def is_3d(self) -> bool:
        return len(self.spatial_shape) == 3

    @abstractmethod
    def read_slab(self, z_start: int | None = None, z_end: int | None = None) -> np.ndarray:
        """Read all channels for Z-range ``[z_start, z_end)`` (or full 2D image)."""

    def close(self) -> None:
        pass

    def __enter__(self) -> VolumeReader:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class _ArrayVolumeReader(VolumeReader):
    def __init__(self, array: np.ndarray, channel_axis: int = -1) -> None:
        ch_first, _ = move_channel_axis_to_first(array, channel_axis=channel_axis, min_channels=2)
        self._arr = ch_first

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self._arr.shape)

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    def read_slab(self, z_start: int | None = None, z_end: int | None = None) -> np.ndarray:
        if not self.is_3d:
            return np.asarray(self._arr)
        return np.asarray(self._arr[:, slice(z_start, z_end), :, :])


class _ImarisVolumeReader(VolumeReader):
    """Chunked Imaris ``.ims`` reader supporting arbitrary ResolutionLevel & TimePoint."""

    def __init__(
        self,
        path: str | Path,
        *,
        resolution_level: int = 0,
        timepoint: int = 0,
    ) -> None:
        h5py = _require_h5py()
        self.path = Path(path)
        self.resolution_level = int(resolution_level)
        self.timepoint = int(timepoint)
        self._file = h5py.File(self.path, "r")

        tp_path = f"DataSet/ResolutionLevel {self.resolution_level}/TimePoint {self.timepoint}"
        if tp_path not in self._file:
            self._file.close()
            raise KeyError(
                f"Imaris group {tp_path!r} not found in {self.path}."
            )
        tp_group = self._file[tp_path]
        channel_keys = sorted(
            [k for k in tp_group.keys() if k.startswith("Channel ")],
            key=lambda k: int(k.split()[-1]),
        )
        if len(channel_keys) < 2:
            self._file.close()
            raise ValueError(
                f"Expected at least 2 channels under {tp_path!r}, found {len(channel_keys)}."
            )

        self._datasets = [tp_group[k]["Data"] for k in channel_keys]
        raw_z, raw_y, raw_x = (int(d) for d in self._datasets[0].shape)

        # Crop Imaris chunk-boundary padding at full resolution using /DataSetInfo/Image attrs.
        z_size, y_size, x_size = raw_z, raw_y, raw_x
        if self.resolution_level == 0 and "DataSetInfo/Image" in self._file:
            img_attrs = self._file["DataSetInfo/Image"].attrs
            attr_x = _decode_imaris_attr(img_attrs, "X")
            attr_y = _decode_imaris_attr(img_attrs, "Y")
            attr_z = _decode_imaris_attr(img_attrs, "Z")
            if attr_x and attr_x.isdigit():
                x_size = min(raw_x, int(attr_x))
            if attr_y and attr_y.isdigit():
                y_size = min(raw_y, int(attr_y))
            if attr_z and attr_z.isdigit():
                z_size = min(raw_z, int(attr_z))

        self._shape = (len(self._datasets), z_size, y_size, x_size)
        self._dtype = self._datasets[0].dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def read_slab(self, z_start: int | None = None, z_end: int | None = None) -> np.ndarray:
        _, z_lim, y_lim, x_lim = self._shape
        z0 = 0 if z_start is None else max(0, z_start)
        z1 = z_lim if z_end is None else min(z_lim, z_end)
        slabs = [np.asarray(ds[z0:z1, :y_lim, :x_lim]) for ds in self._datasets]
        return np.stack(slabs, axis=0)

    def close(self) -> None:
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None


def _find_first_hdf5_dataset(group: Any) -> Any:
    """Recursively locate the first 3D or 4D dataset in an HDF5 file."""
    h5py = _require_h5py()
    found: list[Any] = []

    def _visit(_name: str, obj: Any) -> None:
        if not found and isinstance(obj, h5py.Dataset) and obj.ndim in (3, 4):
            found.append(obj)

    group.visititems(_visit)
    if not found:
        raise ValueError("No 3D or 4D numeric dataset found in HDF5 file.")
    return found[0]


class _HDF5VolumeReader(VolumeReader):
    """Chunked generic HDF5 (``.h5`` / ``.hdf5``) volume reader."""

    def __init__(
        self,
        path: str | Path,
        *,
        dataset: str | None = None,
        channel_axis: int = 0,
    ) -> None:
        h5py = _require_h5py()
        self.path = Path(path)
        self._file = h5py.File(self.path, "r")
        if dataset is not None:
            if dataset not in self._file:
                self._file.close()
                raise KeyError(f"Dataset {dataset!r} not found in HDF5 file {self.path}.")
            ds = self._file[dataset]
        else:
            ds = _find_first_hdf5_dataset(self._file)

        if ds.ndim not in (3, 4):
            self._file.close()
            raise ValueError(
                f"Expected a 3D (2D+C) or 4D (3D+C) HDF5 dataset, got shape {ds.shape}."
            )
        self._ds = ds
        self._channel_axis = channel_axis % ds.ndim
        dims = list(int(s) for s in ds.shape)
        c_size = dims.pop(self._channel_axis)
        if c_size < 2:
            self._file.close()
            raise ValueError(
                f"Expected >= 2 channels along channel_axis={channel_axis}, got {c_size}."
            )
        self._shape = (c_size, *dims)
        self._dtype = ds.dtype

        # Identify which raw axis corresponds to Z (the first spatial axis in 4D)
        if ds.ndim == 4:
            spatial_axes = [ax for ax in range(4) if ax != self._channel_axis]
            self._z_axis_raw = spatial_axes[0]
        else:
            self._z_axis_raw = -1

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def read_slab(self, z_start: int | None = None, z_end: int | None = None) -> np.ndarray:
        if not self.is_3d:
            raw = np.asarray(self._ds[...])
            return np.moveaxis(raw, self._channel_axis, 0)
        idx = [slice(None)] * 4
        idx[self._z_axis_raw] = slice(z_start, z_end)
        raw = np.asarray(self._ds[tuple(idx)])
        return np.moveaxis(raw, self._channel_axis, 0)

    def close(self) -> None:
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None


def _resolve_zarr_array(root: Any, dataset: str | None) -> Any:
    """Resolve a Zarr array from either a direct array store or an OME-Zarr group."""
    if hasattr(root, "shape") and hasattr(root, "dtype"):
        if dataset is not None:
            raise ValueError(
                f"Zarr store is already an array (shape={root.shape}); cannot index dataset={dataset!r}."
            )
        return root

    # Zarr Group (e.g. OME-Zarr multiscale pyramid)
    if dataset is not None:
        return root[dataset]

    for candidate in ("0", "s0", "data"):
        if candidate in root:
            obj = root[candidate]
            if hasattr(obj, "shape") and hasattr(obj, "dtype"):
                return obj

    # Fallback: first 3D/4D array key
    for key in root.keys():
        obj = root[key]
        if hasattr(obj, "shape") and hasattr(obj, "dtype") and len(obj.shape) in (3, 4):
            return obj

    raise ValueError("No 3D or 4D Zarr array found inside Zarr group.")


class _ZarrVolumeReader(VolumeReader):
    """Chunked Zarr v2/v3 (and OME-Zarr) volume reader."""

    def __init__(
        self,
        path: str | Path,
        *,
        dataset: str | None = None,
        channel_axis: int = 0,
    ) -> None:
        zarr = _require_zarr()
        self.path = Path(path)
        root = zarr.open(str(self.path), mode="r")
        arr = _resolve_zarr_array(root, dataset)

        if len(arr.shape) not in (3, 4):
            raise ValueError(
                f"Expected a 3D (2D+C) or 4D (3D+C) Zarr array, got shape {arr.shape}."
            )
        self._arr = arr
        self._channel_axis = channel_axis % len(arr.shape)
        dims = list(int(s) for s in arr.shape)
        c_size = dims.pop(self._channel_axis)
        if c_size < 2:
            raise ValueError(
                f"Expected >= 2 channels along channel_axis={channel_axis}, got {c_size}."
            )
        self._shape = (c_size, *dims)
        self._dtype = np.dtype(arr.dtype)

        if len(arr.shape) == 4:
            spatial_axes = [ax for ax in range(4) if ax != self._channel_axis]
            self._z_axis_raw = spatial_axes[0]
        else:
            self._z_axis_raw = -1

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def read_slab(self, z_start: int | None = None, z_end: int | None = None) -> np.ndarray:
        if not self.is_3d:
            raw = np.asarray(self._arr[...])
            return np.moveaxis(raw, self._channel_axis, 0)
        idx = [slice(None)] * 4
        idx[self._z_axis_raw] = slice(z_start, z_end)
        raw = np.asarray(self._arr[tuple(idx)])
        return np.moveaxis(raw, self._channel_axis, 0)


class _TiffVolumeReader(VolumeReader):
    """2D/3D multi-channel TIFF volume reader."""

    def __init__(self, path: str | Path, *, channel_axis: int = 0) -> None:
        import tifffile

        self.path = Path(path)
        with tifffile.TiffFile(self.path) as tif:
            series = tif.series[0] if tif.series else None
            if series is not None and len(series.shape) == 4:
                arr = series.asarray()
                axes = series.axes.upper()
                if "C" in axes:
                    c_ax = axes.index("C")
                    ch_first = np.moveaxis(arr, c_ax, 0)
                else:
                    ch_first = np.moveaxis(arr, channel_axis % 4, 0)
                self._arr = ch_first
            else:
                self._arr = load_multichannel_tiff(self.path, channel_axis=0)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self._arr.shape)

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    def read_slab(self, z_start: int | None = None, z_end: int | None = None) -> np.ndarray:
        if not self.is_3d:
            return np.asarray(self._arr)
        return np.asarray(self._arr[:, slice(z_start, z_end), :, :])


def open_volume(
    source: str | Path | np.ndarray,
    *,
    dataset: str | None = None,
    channel_axis: int | None = None,
    resolution_level: int = 0,
    timepoint: int = 0,
) -> VolumeReader:
    """Open a 2D or 3D multi-channel volume from NumPy, TIFF, Zarr, HDF5, or Imaris ``.ims``."""
    if isinstance(source, np.ndarray):
        return _ArrayVolumeReader(source, channel_axis=-1 if channel_axis is None else channel_axis)

    fmt = detect_volume_format(source)
    if fmt == "ims":
        return _ImarisVolumeReader(
            source,
            resolution_level=resolution_level,
            timepoint=timepoint,
        )
    if fmt == "hdf5":
        return _HDF5VolumeReader(
            source,
            dataset=dataset,
            channel_axis=0 if channel_axis is None else channel_axis,
        )
    if fmt == "zarr":
        return _ZarrVolumeReader(
            source,
            dataset=dataset,
            channel_axis=0 if channel_axis is None else channel_axis,
        )
    return _TiffVolumeReader(
        source,
        channel_axis=0 if channel_axis is None else channel_axis,
    )


class VolumeWriter(ABC):
    """Abstract chunked writer accepting ``(C, *slab_shape)`` arrays."""

    @abstractmethod
    def write_slab(
        self,
        slab_ch_first: np.ndarray,
        z_start: int | None = None,
        z_end: int | None = None,
    ) -> None:
        """Write a channel-first slab to disk."""

    def close(self) -> None:
        pass

    def __enter__(self) -> VolumeWriter:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class _HDF5VolumeWriter(VolumeWriter):
    def __init__(
        self,
        path: str | Path,
        shape_ch_first: tuple[int, ...],
        dtype: np.dtype,
        *,
        dataset: str = "data",
        compression: str | None = "lzf",
        chunk_z: int = 16,
    ) -> None:
        h5py = _require_h5py()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(out_path, "w")

        if len(shape_ch_first) == 4:
            _, z, h, w = shape_ch_first
            chunks = (1, min(chunk_z, z), min(256, h), min(256, w))
        else:
            _, h, w = shape_ch_first
            chunks = (1, min(256, h), min(256, w))

        self._ds = self._file.create_dataset(
            dataset,
            shape=shape_ch_first,
            dtype=dtype,
            chunks=chunks,
            compression=compression,
        )
        self._is_3d = len(shape_ch_first) == 4

    def write_slab(
        self,
        slab_ch_first: np.ndarray,
        z_start: int | None = None,
        z_end: int | None = None,
    ) -> None:
        if not self._is_3d:
            self._ds[...] = slab_ch_first
        else:
            self._ds[:, slice(z_start, z_end), :, :] = slab_ch_first

    def close(self) -> None:
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None


class _ImarisVolumeWriter(VolumeWriter):
    """Chunked Imaris ``.ims`` writer (Bitplane HDF5 ResolutionLevel 0 layout)."""

    def __init__(
        self,
        path: str | Path,
        shape_ch_first: tuple[int, ...],
        dtype: np.dtype,
        *,
        compression: str | None = "gzip",
        chunk_z: int = 16,
        template_ims_path: str | Path | None = None,
    ) -> None:
        h5py = _require_h5py()
        if len(shape_ch_first) != 4:
            raise ValueError(
                f"Imaris (.ims) export requires a 3D multi-channel volume (C, Z, H, W), "
                f"got shape {shape_ch_first}."
            )
        n_channels, z, h, w = shape_ch_first
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(out_path, "w")

        # Root Imaris HDF5 attributes
        self._file.attrs["DataSetDirectoryName"] = _encode_imaris_attr("DataSet")
        self._file.attrs["DataSetInfoDirectoryName"] = _encode_imaris_attr("DataSetInfo")
        self._file.attrs["ImarisDataSet"] = _encode_imaris_attr("ImarisDataSet")
        self._file.attrs["ImarisVersion"] = _encode_imaris_attr("5.5.0")
        self._file.attrs["NumberOfDataSets"] = np.array([1], dtype=np.uint32)

        # Copy DataSetInfo metadata from source .ims when available
        copied_info = False
        if template_ims_path is not None and Path(template_ims_path).suffix.lower() == ".ims":
            try:
                with h5py.File(template_ims_path, "r") as src:
                    if "DataSetInfo" in src:
                        src.copy("DataSetInfo", self._file)
                        copied_info = True
            except OSError:
                copied_info = False

        if not copied_info:
            info = self._file.create_group("DataSetInfo")
            img_info = info.create_group("Image")
            img_info.attrs["X"] = _encode_imaris_attr(str(w))
            img_info.attrs["Y"] = _encode_imaris_attr(str(h))
            img_info.attrs["Z"] = _encode_imaris_attr(str(z))
            img_info.attrs["ExtMin0"] = _encode_imaris_attr("0.0")
            img_info.attrs["ExtMin1"] = _encode_imaris_attr("0.0")
            img_info.attrs["ExtMin2"] = _encode_imaris_attr("0.0")
            img_info.attrs["ExtMax0"] = _encode_imaris_attr(str(float(w)))
            img_info.attrs["ExtMax1"] = _encode_imaris_attr(str(float(h)))
            img_info.attrs["ExtMax2"] = _encode_imaris_attr(str(float(z)))
            for c in range(n_channels):
                ch_info = info.create_group(f"Channel {c}")
                ch_info.attrs["Name"] = _encode_imaris_attr(f"Channel {c + 1}")
        elif "DataSetInfo/Image" in self._file:
            img_info = self._file["DataSetInfo/Image"]
            img_info.attrs["X"] = _encode_imaris_attr(str(w))
            img_info.attrs["Y"] = _encode_imaris_attr(str(h))
            img_info.attrs["Z"] = _encode_imaris_attr(str(z))

        chunks = (min(chunk_z, z), min(256, h), min(256, w))
        tp_group = self._file.create_group("DataSet/ResolutionLevel 0/TimePoint 0")
        self._channel_groups = []
        self._datasets = []
        self._ch_min = np.full(n_channels, np.inf, dtype=np.float64)
        self._ch_max = np.full(n_channels, -np.inf, dtype=np.float64)
        for c in range(n_channels):
            ch_grp = tp_group.create_group(f"Channel {c}")
            ch_grp.attrs["ImageSizeX"] = _encode_imaris_attr(str(w))
            ch_grp.attrs["ImageSizeY"] = _encode_imaris_attr(str(h))
            ch_grp.attrs["ImageSizeZ"] = _encode_imaris_attr(str(z))
            ch_grp.attrs["ImageBlockSizeX"] = _encode_imaris_attr(str(chunks[2]))
            ch_grp.attrs["ImageBlockSizeY"] = _encode_imaris_attr(str(chunks[1]))
            ch_grp.attrs["ImageBlockSizeZ"] = _encode_imaris_attr(str(chunks[0]))
            ds = ch_grp.create_dataset(
                "Data",
                shape=(z, h, w),
                dtype=dtype,
                chunks=chunks,
                compression=compression,
            )
            self._channel_groups.append(ch_grp)
            self._datasets.append(ds)

    def write_slab(
        self,
        slab_ch_first: np.ndarray,
        z_start: int | None = None,
        z_end: int | None = None,
    ) -> None:
        sl = slice(z_start, z_end)
        for c, ds in enumerate(self._datasets):
            data_c = slab_ch_first[c]
            ds[sl, :, :] = data_c
            c_min = float(np.min(data_c))
            c_max = float(np.max(data_c))
            if c_min < self._ch_min[c]:
                self._ch_min[c] = c_min
            if c_max > self._ch_max[c]:
                self._ch_max[c] = c_max

    def close(self) -> None:
        if getattr(self, "_file", None) is not None:
            for c, ch_grp in enumerate(self._channel_groups):
                lo = 0.0 if not np.isfinite(self._ch_min[c]) else self._ch_min[c]
                hi = 0.0 if not np.isfinite(self._ch_max[c]) else self._ch_max[c]
                ch_grp.attrs["HistogramMin"] = _encode_imaris_attr(f"{lo:.6g}")
                ch_grp.attrs["HistogramMax"] = _encode_imaris_attr(f"{hi:.6g}")
            self._file.close()
            self._file = None


class _ZarrVolumeWriter(VolumeWriter):
    """Chunked Zarr writer compatible with both Zarr v2 and Zarr v3."""

    def __init__(
        self,
        path: str | Path,
        shape_ch_first: tuple[int, ...],
        dtype: np.dtype,
        *,
        chunk_z: int = 16,
    ) -> None:
        zarr = _require_zarr()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if len(shape_ch_first) == 4:
            _, z, h, w = shape_ch_first
            chunks = (1, min(chunk_z, z), min(256, h), min(256, w))
        else:
            _, h, w = shape_ch_first
            chunks = (1, min(256, h), min(256, w))

        if _zarr_major_version(zarr) >= 3:
            self._arr = zarr.create_array(
                store=str(out_path),
                shape=shape_ch_first,
                chunks=chunks,
                dtype=dtype,
                overwrite=True,
            )
        else:
            self._arr = zarr.open_array(
                str(out_path),
                mode="w",
                shape=shape_ch_first,
                chunks=chunks,
                dtype=dtype,
            )
        self._is_3d = len(shape_ch_first) == 4

    def write_slab(
        self,
        slab_ch_first: np.ndarray,
        z_start: int | None = None,
        z_end: int | None = None,
    ) -> None:
        if not self._is_3d:
            self._arr[...] = slab_ch_first
        else:
            self._arr[:, slice(z_start, z_end), :, :] = slab_ch_first


class _TiffVolumeWriter(VolumeWriter):
    """2D / 3D TIFF volume writer."""

    def __init__(
        self,
        path: str | Path,
        shape_ch_first: tuple[int, ...],
        dtype: np.dtype,
    ) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._shape = shape_ch_first
        self._dtype = np.dtype(dtype)
        self._is_3d = len(shape_ch_first) == 4
        self._buffer = np.empty(shape_ch_first, dtype=self._dtype)

    def write_slab(
        self,
        slab_ch_first: np.ndarray,
        z_start: int | None = None,
        z_end: int | None = None,
    ) -> None:
        if not self._is_3d:
            self._buffer[...] = slab_ch_first
        else:
            self._buffer[:, slice(z_start, z_end), :, :] = slab_ch_first

    def close(self) -> None:
        import tifffile

        if not self._is_3d:
            bit_depth = 32 if np.issubdtype(self._dtype, np.floating) else (
                8 if self._dtype == np.uint8 else 16
            )
            save_multichannel_tiff(
                self._path,
                self._buffer,
                channel_axis=0,
                normalize_per_channel=False,
                bit_depth=bit_depth,
            )
        else:
            # Save 4D (C, Z, H, W) as OME/ImageJ-friendly (Z, C, Y, X) stack
            zyx = np.moveaxis(self._buffer, 0, 1)
            tifffile.imwrite(
                self._path,
                zyx,
                photometric="minisblack",
                metadata={"axes": "ZCYX"},
            )


def create_volume_writer(
    path: str | Path,
    shape_ch_first: tuple[int, ...],
    dtype: np.dtype | type = np.float32,
    *,
    dataset: str = "data",
    compression: str | None = "lzf",
    chunk_z: int = 16,
    template_ims_path: str | Path | None = None,
) -> VolumeWriter:
    """Create an output chunked volume writer inferred from file suffix."""
    fmt = detect_volume_format(path)
    np_dtype = np.dtype(dtype)
    if fmt == "ims":
        return _ImarisVolumeWriter(
            path,
            shape_ch_first,
            np_dtype,
            compression="gzip" if compression == "lzf" else compression,
            chunk_z=chunk_z,
            template_ims_path=template_ims_path,
        )
    if fmt == "hdf5":
        return _HDF5VolumeWriter(
            path,
            shape_ch_first,
            np_dtype,
            dataset=dataset,
            compression=compression,
            chunk_z=chunk_z,
        )
    if fmt == "zarr":
        return _ZarrVolumeWriter(
            path,
            shape_ch_first,
            np_dtype,
            chunk_z=chunk_z,
        )
    return _TiffVolumeWriter(path, shape_ch_first, np_dtype)


def _scale_slab_for_output(
    slab_float: np.ndarray,
    output_dtype: np.dtype,
    channel_maxes: np.ndarray | None,
) -> np.ndarray:
    """Cast a non-negative unmixed float slab to float32/float64 or uint16/uint8."""
    if np.issubdtype(output_dtype, np.floating):
        return slab_float.astype(output_dtype, copy=False)

    info = np.iinfo(output_dtype)
    out = np.empty(slab_float.shape, dtype=output_dtype)
    for c in range(slab_float.shape[0]):
        ch = slab_float[c].astype(np.float64, copy=False)
        if channel_maxes is not None and channel_maxes[c] > 0.0:
            ch = ch / channel_maxes[c]
        scaled = np.clip(float(info.max) * ch, 0.0, float(info.max))
        out[c] = np.floor(scaled + 0.5).astype(output_dtype)
    return out


def unmix_volume(
    input_source: str | Path | np.ndarray,
    output_path: str | Path | None = None,
    *,
    dataset: str | None = None,
    output_dataset: str = "data",
    channel_axis: int | None = None,
    resolution_level: int = 0,
    timepoint: int = 0,
    chunk_z: int = 16,
    bg_percentile: float = 0.0,
    normalize_input: bool = True,
    bin_factor: BinFactor = 16,
    q_n: int = 100,
    max_iter: int = 200,
    step_size: float = 0.2,
    clamp_interval: int | None = 50,
    update_mode: Literal["simultaneous", "sequential"] = "simultaneous",
    tol: float | None = None,
    pairs: Any = None,
    backend: BackendName = "auto",
    device: str = "auto",
    output_dtype: np.dtype | type = np.float32,
    return_unmixed: bool | None = None,
    compression: str | None = "lzf",
    mine_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
    progress: bool | None = None,
) -> UnmixingResult:
    """Out-of-core streaming PICASSO unmixing for large 2D/3D volumes.

    Works seamlessly with **Zarr (v2/v3 & OME-Zarr)**, **HDF5 (``.h5``/``.hdf5``)**,
    **Imaris (``.ims``)**, **TIFF**, and in-memory NumPy arrays.

    Pipeline (O(1 Z-slab) peak RAM & VRAM):
    1. **Streaming statistics & binning pass:** Reads ``chunk_z`` slices at a
       time, measures per-channel peak/background statistics, and builds the
       compact binned representation ``(C, Z_b, H_b, W_b)``.
    2. **Fast PICASSO estimation:** Runs PICASSO on the binned volume using the
       selected backend (``"auto"`` -> CUDA PyTorch when available, else NumPy;
       or explicit ``"torch"``, ``"mine"``, ``"numpy"``) to estimate the
       ``(C, C)`` unmixing matrix ``UMM``.
    3. **Streaming unmixing & write pass:** Streams Z-slabs through ``UMM``
       (on GPU via ``torch.matmul`` when using a PyTorch backend, or CPU BLAS)
       with non-negativity clamping and writes directly to ``output_path``.

    Parameters
    ----------
    input_source:
        Path to ``.ims``, ``.h5``/``.hdf5``, ``.zarr``, ``.tif``/``.tiff``, or
        an in-memory 3D/4D NumPy array.
    output_path:
        Optional path to write the unmixed volume (format inferred by suffix).
    chunk_z:
        Number of Z-slices per streaming slab for 3D volumes (default 16).
    return_unmixed:
        Whether to populate ``result.unmixed`` in memory. Defaults to ``True``
        when ``output_path is None`` and ``False`` when streaming to disk so
        multi-gigabyte outputs never blow up host RAM.
    """
    if return_unmixed is None:
        return_unmixed = output_path is None

    if not (0.0 <= bg_percentile <= 100.0):
        raise ValueError(f"bg_percentile must be within [0, 100], got {bg_percentile}.")

    resolved_backend = resolve_backend(backend, device=device)
    show_progress = verbose if progress is None else bool(progress)
    apply_backend: Literal["numpy", "torch"] = (
        "torch" if resolved_backend in ("torch", "mine") else "numpy"
    )
    out_np_dtype = np.dtype(output_dtype)

    with open_volume(
        input_source,
        dataset=dataset,
        channel_axis=channel_axis,
        resolution_level=resolution_level,
        timepoint=timepoint,
    ) as reader:
        n_channels = reader.n_channels
        spatial_shape = reader.spatial_shape
        factors = resolve_bin_factors(spatial_shape, bin_factor, allow_thin_z=True)

        # ---- Pass 1: Streaming stats + online spatial binning ----
        ch_min = np.full(n_channels, np.inf, dtype=np.float64)
        ch_max = np.full(n_channels, -np.inf, dtype=np.float64)

        reservoir_samples: list[list[np.ndarray]] = [[] for _ in range(n_channels)]
        rng = np.random.default_rng(0)

        if not reader.is_3d:
            slab = reader.read_slab().astype(np.float64, copy=False)
            for c in range(n_channels):
                ch_min[c] = float(np.min(slab[c]))
                ch_max[c] = float(np.max(slab[c]))
                if bg_percentile > 0.0:
                    reservoir_samples[c].append(slab[c].ravel())
            binned_raw = pixel_bin(slab, factors)
            eff_chunk_z = 1
        else:
            z_total, h, w = spatial_shape
            bz, by, bx = factors
            eff_chunk_z = max(bz, (max(1, int(chunk_z)) // bz) * bz)
            zb_total = z_total // bz
            hb_total = h // by
            wb_total = w // bx
            binned_raw = np.zeros((n_channels, zb_total, hb_total, wb_total), dtype=np.float64)

            max_samples_per_slab = max(1024, 200_000 // max(1, (z_total + eff_chunk_z - 1) // eff_chunk_z))
            zb_cursor = 0

            with make_progress(
                z_total,
                desc="Pass 1/3: Binning & stats",
                enabled=show_progress,
                unit="slice",
            ) as pbar:
                for z0 in range(0, z_total, eff_chunk_z):
                    z1 = min(z0 + eff_chunk_z, z_total)
                    slab = reader.read_slab(z0, z1).astype(np.float64, copy=False)
                    for c in range(n_channels):
                        c_min = float(np.min(slab[c]))
                        c_max = float(np.max(slab[c]))
                        if c_min < ch_min[c]:
                            ch_min[c] = c_min
                        if c_max > ch_max[c]:
                            ch_max[c] = c_max
                        if bg_percentile > 0.0:
                            flat_c = slab[c].ravel()
                            if flat_c.size > max_samples_per_slab:
                                idx = rng.choice(flat_c.size, size=max_samples_per_slab, replace=False)
                                reservoir_samples[c].append(flat_c[idx])
                            else:
                                reservoir_samples[c].append(flat_c)

                    valid_z = ((z1 - z0) // bz) * bz
                    if valid_z > 0 and zb_cursor < zb_total:
                        slab_binned = pixel_bin(slab[:, :valid_z, :, :], factors)
                        n_zb = min(slab_binned.shape[1], zb_total - zb_cursor)
                        binned_raw[:, zb_cursor : zb_cursor + n_zb, :, :] = slab_binned[:, :n_zb, :, :]
                        zb_cursor += n_zb
                    pbar.update(z1 - z0)

        # Compute per-channel normalization scale & background level
        scales = np.where(normalize_input & (ch_max > 0.0), ch_max, 1.0)
        bg_levels = np.zeros(n_channels, dtype=np.float64)
        for c in range(n_channels):
            if bg_percentile == 0.0:
                bg_levels[c] = ch_min[c] / scales[c]
            else:
                sample_vec = np.concatenate(reservoir_samples[c]) / scales[c]
                bg_levels[c] = matlab_prctile(sample_vec, bg_percentile)

        # Build exact preprocessed binned volume:
        # When bg_percentile == 0, x/scale - min/scale >= 0 everywhere so binning is exact in 1 pass!
        block_volume = float(np.prod(factors))
        if bg_percentile == 0.0:
            binned_pre = np.empty_like(binned_raw)
            for c in range(n_channels):
                binned_pre[c] = np.maximum(
                    (binned_raw[c] / scales[c]) - (block_volume * bg_levels[c]),
                    0.0,
                )
        else:
            # Re-bin with exact thresholded background subtraction for non-zero bg_percentile
            if not reader.is_3d:
                slab = reader.read_slab().astype(np.float64, copy=False)
                for c in range(n_channels):
                    slab[c] = np.maximum((slab[c] / scales[c]) - bg_levels[c], 0.0)
                binned_pre = pixel_bin(slab, factors)
            else:
                binned_pre = np.zeros_like(binned_raw)
                zb_cursor = 0
                with make_progress(
                    spatial_shape[0],
                    desc="Pass 1b/3: Background-subtracted binning",
                    enabled=show_progress,
                    unit="slice",
                ) as pbar:
                    for z0 in range(0, spatial_shape[0], eff_chunk_z):
                        z1 = min(z0 + eff_chunk_z, spatial_shape[0])
                        valid_z = ((z1 - z0) // factors[0]) * factors[0]
                        if valid_z <= 0 or zb_cursor >= binned_pre.shape[1]:
                            pbar.update(z1 - z0)
                            continue
                        slab = reader.read_slab(z0, z0 + valid_z).astype(np.float64, copy=False)
                        for c in range(n_channels):
                            slab[c] = np.maximum((slab[c] / scales[c]) - bg_levels[c], 0.0)
                        sb = pixel_bin(slab, factors)
                        n_zb = min(sb.shape[1], binned_pre.shape[1] - zb_cursor)
                        binned_pre[:, zb_cursor : zb_cursor + n_zb, :, :] = sb[:, :n_zb, :, :]
                        zb_cursor += n_zb
                        pbar.update(z1 - z0)

        # ---- Stage 2: Fit (C, C) unmixing matrix on compact binned volume ----
        unit_bin = (1,) * len(spatial_shape)
        fit_result = picasso_unmix(
            binned_pre.astype(np.float32, copy=False),
            q_n=q_n,
            max_iter=max_iter,
            step_size=step_size,
            bin_factor=unit_bin,
            clamp_interval=clamp_interval,
            update_mode=update_mode,
            tol=tol,
            channel_axis=0,
            pairs=pairs,
            track_mi=True,
            output_dtype=np.float32,
            verbose=show_progress,
            backend=resolved_backend,
            device=device,
            lazy_binning=True,
            mine_kwargs=mine_kwargs,
        )
        umm = fit_result.unmixing_matrix

        # ---- Stage 3: Stream Z-slabs through UMM (GPU or CPU) -> disk / memory ----
        out_ch_max: np.ndarray | None = None
        if not np.issubdtype(out_np_dtype, np.floating):
            # If exporting integer bit depths (uint16/uint8), first pass finds exact global max
            out_ch_max = np.zeros(n_channels, dtype=np.float64)
            if not reader.is_3d:
                slab = reader.read_slab().astype(np.float64, copy=False)
                for c in range(n_channels):
                    slab[c] = np.maximum((slab[c] / scales[c]) - bg_levels[c], 0.0)
                unm_slab = apply_unmixing_matrix(
                    slab, umm, clamp_nonnegative=True, channel_axis=0,
                    output_dtype=np.float32, backend=apply_backend, device=device,
                )
                for c in range(n_channels):
                    out_ch_max[c] = float(np.max(unm_slab[c]))
            else:
                with make_progress(
                    spatial_shape[0],
                    desc="Pass 3a/3: Scanning output range",
                    enabled=show_progress,
                    unit="slice",
                ) as pbar:
                    for z0 in range(0, spatial_shape[0], eff_chunk_z):
                        z1 = min(z0 + eff_chunk_z, spatial_shape[0])
                        slab = reader.read_slab(z0, z1).astype(np.float64, copy=False)
                        for c in range(n_channels):
                            slab[c] = np.maximum((slab[c] / scales[c]) - bg_levels[c], 0.0)
                        unm_slab = apply_unmixing_matrix(
                            slab, umm, clamp_nonnegative=True, channel_axis=0,
                            output_dtype=np.float32, backend=apply_backend, device=device,
                        )
                        for c in range(n_channels):
                            m = float(np.max(unm_slab[c]))
                            if m > out_ch_max[c]:
                                out_ch_max[c] = m
                        pbar.update(z1 - z0)

        in_memory_out = (
            np.empty(reader.shape, dtype=out_np_dtype) if return_unmixed else None
        )
        template_ims = (
            input_source
            if isinstance(input_source, (str, Path)) and Path(input_source).suffix.lower() == ".ims"
            else None
        )
        writer = (
            create_volume_writer(
                output_path,
                reader.shape,
                dtype=out_np_dtype,
                dataset=output_dataset,
                compression=compression,
                chunk_z=eff_chunk_z,
                template_ims_path=template_ims,
            )
            if output_path is not None
            else None
        )

        try:
            if not reader.is_3d:
                slab = reader.read_slab().astype(np.float64, copy=False)
                for c in range(n_channels):
                    slab[c] = np.maximum((slab[c] / scales[c]) - bg_levels[c], 0.0)
                unm_f = apply_unmixing_matrix(
                    slab, umm, clamp_nonnegative=True, channel_axis=0,
                    output_dtype=np.float32, backend=apply_backend, device=device,
                )
                unm_typed = _scale_slab_for_output(unm_f, out_np_dtype, out_ch_max)
                if writer is not None:
                    writer.write_slab(unm_typed)
                if in_memory_out is not None:
                    in_memory_out[...] = unm_typed
            else:
                with make_progress(
                    spatial_shape[0],
                    desc="Pass 3/3: Unmixing & writing",
                    enabled=show_progress,
                    unit="slice",
                ) as pbar:
                    for z0 in range(0, spatial_shape[0], eff_chunk_z):
                        z1 = min(z0 + eff_chunk_z, spatial_shape[0])
                        slab = reader.read_slab(z0, z1).astype(np.float64, copy=False)
                        for c in range(n_channels):
                            slab[c] = np.maximum((slab[c] / scales[c]) - bg_levels[c], 0.0)
                        unm_f = apply_unmixing_matrix(
                            slab, umm, clamp_nonnegative=True, channel_axis=0,
                            output_dtype=np.float32, backend=apply_backend, device=device,
                        )
                        unm_typed = _scale_slab_for_output(unm_f, out_np_dtype, out_ch_max)
                        if writer is not None:
                            writer.write_slab(unm_typed, z0, z1)
                        if in_memory_out is not None:
                            in_memory_out[:, z0:z1, :, :] = unm_typed
                        pbar.update(z1 - z0)
        finally:
            if writer is not None:
                writer.close()

    return UnmixingResult(
        unmixed=in_memory_out,
        unmixing_matrix=umm,
        log=fit_result.log,
    )
