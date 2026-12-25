# picasso-py

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Paper: Nature Communications 2022](https://img.shields.io/badge/Nature%20Communications-2022-brightgreen.svg)](https://doi.org/10.1038/s41467-022-30168-z)

**Standalone Python implementation of PICASSO** (*Process of ultra-multiplexed Imaging of biomoleCules viA the unmixing of the Signals of Spectrally Overlapping fluorophores*) for blind spectral unmixing of arbitrary **$N$-channel 2D images and 3D fluorescence microscopy volumes** — with zero MATLAB dependency, optional **PyTorch CUDA GPU acceleration**, and **out-of-core streaming** for large **Imaris (`.ims`)**, **HDF5**, **Zarr**, and **TIFF** volumes.

> **Attribution:** `picasso-py` is an independent, standalone Python port and $N$-channel / 3D / GPU generalization of the PICASSO algorithm introduced by **Seo et al., *Nature Communications* 13, 2475 (2022)** ([paper](https://doi.org/10.1038/s41467-022-30168-z) | [PMC9072354](https://pmc.ncbi.nlm.nih.gov/articles/PMC9072354/)) and its original 3-color MATLAB reference release ([`NICALab/PICASSO`](https://github.com/NICALab/PICASSO)).

---

## Visual Result (3-Color Mouse Hippocampus)

Blind unmixing of a single-excitation 3-channel mouse brain slice (`PV-CF488A`, `NeuN-ATTO514`, `GFAP-ATTO532`, `1024 × 1024 × 3`, 200 iterations — demo data from [`NICALab/PICASSO`](https://github.com/NICALab/PICASSO)), reducing mean off-diagonal mutual information by **79%** (`1.685 → 0.354 bits`) with full-resolution output:

![3-color PICASSO unmixing comparison](docs/assets/3color_comparison.png)

![3-color PICASSO convergence diagnostics](docs/assets/3color_convergence.png)

---

## Key Features

- **100% standalone pure Python core:** Depends only on `numpy`, `scipy`, and `tifffile` — no MATLAB runtime, no mandatory deep-learning framework, and no GUI dependency.
- **Generalized $N$-channel 2D & 3D support:** Unmixes 2, 3, 4, …, $N$ channels in `(H, W, C)` / `(C, H, W)` or 3D `(Z, H, W, C)` / `(C, Z, H, W)` layouts, plus optional directed `(sink, source)` channel-pair subsets.
- **Full-resolution output guaranteed:** Spatial/3D block binning is strictly an internal temporary step used only to estimate the $N \times N$ unmixing matrix (`UMM`); the unmixed output always retains your exact original voxel resolution.
- **Exact lazy-binning speedup:** Exploits the linearity of block summation ($\operatorname{bin}(\mathbf{C}\mathbf{V}) = \mathbf{C}\operatorname{bin}(\mathbf{V})$) to evolve only the compact binned representation between non-negativity clamping checkpoints (~40× less full-volume memory traffic with exact `r = 1.0000` equivalence).
- **Out-of-core streaming for large 3D volumes (`unmix_volume`):** Processes Z-slabs with $O(1\text{ slab})$ peak RAM & VRAM across:
  - **Imaris (`.ims`):** Reads `/DataSet/ResolutionLevel <L>/TimePoint <T>/Channel <C>/Data`, strips Imaris chunk-boundary padding via `/DataSetInfo/Image`, and writes Imaris-compatible `.ims` outputs with `HistogramMin`/`HistogramMax` and preserved `/DataSetInfo` metadata.
  - **HDF5 (`.h5` / `.hdf5`):** Auto-detected or explicit dataset paths with chunked compressed read/write.
  - **Zarr (`.zarr`):** Supports both **Zarr v2 and Zarr v3**, including OME-Zarr multiscale groups (`"0"`, `"s0"`).
  - **Multi-page / 3D TIFF (`.tif` / `.tiff`):** Compatible with ImageJ/Fiji and MATLAB.
- **Three interchangeable compute backends:**
  - `backend="numpy"` *(default)*: Exact Nelder–Mead simplex MI minimization matching Seo et al. (2022) and MATLAB `PICASSO_3C.m` (supports both `update_mode="simultaneous"` and `update_mode="sequential"`).
  - `backend="torch"`: Optional PyTorch CUDA/CPU zero-sync, all-pairs batched coarse-to-fine GPU histogram-MI search + chunked GPU `torch.matmul` — exact same quantized Shannon MI objective, deterministic, and up to **4.8× faster** on large 3D volumes.
  - `backend="mine"`: Optional PyTorch CUDA/CPU **Mutual Information Neural Estimation (MINE)** (Belghazi et al., 2018; inspired by [`nygctech/PICASSO`](https://github.com/nygctech/PICASSO)) using a batched multi-pair statistics MLP trained on GPU mini-batches.
  - `backend="auto"`: Automatically selects `"torch"` on CUDA when available, falling back cleanly to `"numpy"`.

---

## Mathematical Formulation

Given an $N$-channel mixed image or volume $\mathbf{X}^{(0)}$, PICASSO iteratively estimates pairwise spillover coefficients $\alpha_{i,j}^{(k)}$ by minimizing quantized Shannon mutual information $I(\cdot;\cdot)$ on spatially binned channels:

$$\alpha_{i,j}^{(k)} = \arg\min_{\lambda}\; I\!\left(q\!\left(\operatorname{bin}\!\left(X_i^{(k)}\right) - \lambda\,\operatorname{bin}\!\left(X_j^{(k)}\right)\right);\; q\!\left(\operatorname{bin}\!\left(X_j^{(k)}\right)\right)\right)$$

and updates the channels and cumulative unmixing matrix $\mathbf{U}^{(k)}$ progressively with step size $\gamma$:

$$\mathbf{C}^{(k)} = \mathbf{I}_N + \gamma \mathbf{A}^{(k)}, \qquad A^{(k)}_{i,j} = -\alpha^{(k)}_{i,j}\;\;(i \ne j),\quad A^{(k)}_{i,i} = 0$$

$$\mathbf{X}^{(k+1)} = \mathbf{C}^{(k)} \mathbf{X}^{(k)}, \qquad \mathbf{U}^{(k+1)} = \mathbf{C}^{(k)} \mathbf{U}^{(k)}$$

with negativity-ratio damping (`0.9e-3` threshold), periodic non-negativity enforcement every 50 iterations, and final non-negativity clamping.

With `backend="mine"`, mutual information is instead estimated continuously via the **Donsker–Varadhan variational lower bound** trained with a batched MLP $T_\theta$:

$$I(X; Y) \ge \sup_{\theta}\Big(\mathbb{E}_{(x,y)\sim P_{XY}}[T_\theta(x, y)] - \log \mathbb{E}_{x\sim P_X,\, y\sim P_Y}\!\big[e^{T_\theta(x, y)}\big]\Big)$$

---

## Installation

```bash
git clone <your-repo-url> picasso_py
cd picasso_py

# Core standalone package (numpy, scipy, tifffile)
pip install -e .

# Add HDF5 (.h5/.hdf5), Imaris (.ims), and Zarr (.zarr) support
pip install -e ".[volumes]"

# Add PyTorch GPU backends (install CUDA-enabled PyTorch matching your GPU driver)
pip install -e ".[gpu]"

# Everything (volumes + GPU + matplotlib visualization)
pip install -e ".[all]"
```

> **Tip (offline / existing Conda environment with PyTorch & h5py):**
> ```bash
> pip install -e . --no-build-isolation --no-deps
> ```

---

## Quick Start

### 1. Python API (2D Images & 3D In-Memory Volumes)

```python
from picasso_py import (
    apply_unmixing_matrix,
    load_multichannel_tiff,
    picasso_unmix,
    remove_background,
    save_multichannel_tiff,
)

# Load any N-channel multi-page TIFF (channel_axis=-1 -> (H, W, N); pass 0 for (N, H, W))
raw = load_multichannel_tiff("sample_3color.tif")
preprocessed = remove_background(raw, percentile=0.0)

# Pure CPU NumPy (exact MATLAB Nelder-Mead parity)
result = picasso_unmix(preprocessed, max_iter=200, backend="numpy")

# PyTorch CUDA batched histogram-MI (deterministic, fast on GPU)
result_gpu = picasso_unmix(preprocessed, max_iter=200, backend="torch", device="cuda")

# PyTorch CUDA MINE neural backend
result_mine = picasso_unmix(preprocessed, max_iter=200, step_size=0.02, backend="mine", device="cuda")

save_multichannel_tiff("sample_unmixed.tif", result.unmixed)

# Transfer the estimated N x N unmixing matrix to another tile, Z-slice, or volume
other_unmixed = apply_unmixing_matrix(preprocessed, result.unmixing_matrix, backend="auto")
```

### 2. Out-of-Core Streaming for Large 3D Volumes (`.ims`, `.h5`, `.zarr`, `.tif`)

```python
from picasso_py import unmix_volume

# Streams Z-slabs with O(1 slab) peak RAM & VRAM
res = unmix_volume(
    "brain_volume.ims",            # also supports .h5, .hdf5, .zarr, .tif, or NumPy arrays
    "brain_volume_unmixed.ims",    # output format inferred from extension
    chunk_z=16,                    # Z-slices per streaming slab
    bin_factor=(2, 16, 16),        # (bin_z, bin_y, bin_x) — only used for UMM estimation
    bg_percentile=0.0,             # try 1.0-5.0 if camera offset / dark pixels are present
    backend="auto",                # uses CUDA PyTorch when available, else CPU NumPy
    device="cuda",
    output_dtype="uint16",         # or "float32"
)
```

### 3. Command-Line Interface

```bash
# 2D TIFF with visual comparison & convergence plots
picasso-unmix sample_3color.tif \
    -o results/sample_unmixed.tif \
    --backend auto \
    --save-matrix results/umm.csv \
    --save-comparison results/comparison.png \
    --save-convergence results/convergence.png

# Large 3D Imaris / HDF5 / Zarr volume streamed on GPU
picasso-unmix volume.ims -o volume_unmixed.ims \
    --backend torch --device cuda \
    --bin-z 2 --bin-factor 16 --chunk-z 16 --bit-depth 16
```

### 4. Standalone Examples

Both example scripts work immediately out of the box (using `--input <file.tif>` when provided, or automatically synthesizing a realistic fluorescence test dataset when run without external data):

```bash
python examples/three_color_unmixing.py
python examples/benchmark_backends.py
```

---

## Choosing a Backend & Parameter Guide

### Backend Comparison

| Backend | Objective | Optimizer | Best For |
| :--- | :--- | :--- | :--- |
| `numpy` | Exact quantized Shannon MI | 1D Nelder–Mead (CPU) | Exact Seo et al. (2022) / MATLAB parity, zero GPU dependencies |
| `torch` | Exact quantized Shannon MI | Zero-sync all-pairs batched GPU grid search | Fast deterministic GPU unmixing, global MI minimum, high-$N$ channels & large 3D volumes |
| `mine` | Donsker–Varadhan variational MI bound | Batched GPU MLP + Adam | Continuous histogram-free neural MI estimation (`nygctech/PICASSO` style) |

### Practical Parameter Tips

The paper's defaults (`step_size=0.2`, `max_iter=200`, `q_n=100`, `clamp_interval=50`) work well on most datasets without tuning. When adapting to new microscopes or huge 3D volumes:

| Parameter | Default | Guidance |
| :--- | :--- | :--- |
| `bg_percentile` | `0.0` | Raise to `1.0–5.0` if your volume has camera offset, dead dark pixels, or diffuse background haze. |
| `bin_factor` | `16` | Target roughly **4,000–65,000 binned voxels** for MI estimation (e.g. `4` for `256×256`, `16` for `1024×1024`, `(2, 16, 16)` for `32×1024×1024`, `(8, 32, 32)` for `500×2048×2048`). Output stays full resolution. |
| `max_iter` / `tol` | `200` / `None` | Inspect `plot_convergence(res.log)`; raise `max_iter` to `300–400` if MI is still dropping, or pass `tol=1e-3` for early stopping. |
| `pairs` | `None` (all) | For 6–15+ colors, optionally restrict to spectrally neighboring `(sink, source)` pairs to prevent spurious subtraction between distant wavelengths. |

---

## Benchmarks (NVIDIA RTX 3080 12 GB + 24-Thread CPU)

Reproducible via `python examples/benchmark_backends.py`:

### 1. Real 2D Microscopy Image (`1024 × 1024 × 3`, 200 iterations)

| Backend / Mode | Runtime | Off-Diagonal MI (bits) | Pearson $r$ vs. Eager NumPy |
| :--- | ---: | ---: | :--- |
| `numpy` (eager) | 14.85s | `1.6851 → 0.3537` | Reference |
| `numpy` (`lazy_binning=True`, default) | 9.14s | `1.6851 → 0.3537` | `[1.0000, 1.0000, 1.0000]` |
| `torch` CUDA (batched hist-MI, 200 it) | **3.43s** | `1.6851 → 0.3580` | `[0.9889, 0.9997, 0.9999]` |
| `torch` CUDA (batched hist-MI, 50 it) | **0.78s** | `1.6851 → 0.4347` | `[0.9850, 0.9947, 0.9991]` |
| `mine` CUDA (neural MINE, 200 it) | 9.35s | `1.6851 → 0.4280` | `[0.9826, 0.9941, 0.9997]` |

### 2. Large 3D Volume Out-of-Core HDF5 Streaming (`6 × 64 × 512 × 512`, ~402 MB, 80 iterations, end-to-end disk read + write)

| Backend | End-to-End Runtime | Off-Diagonal MI (bits) | Speedup |
| :--- | ---: | ---: | ---: |
| `numpy` CPU streaming | 39.64s | `0.4578 → 0.3223` | 1.0× |
| `torch` CUDA streaming | **8.19s** | `0.4578 → 0.2674` | **4.8×** |
| `mine` CUDA streaming | **8.46s** | `0.4578 → 0.3519` | **4.7×** |

---

## Project Structure

```text
picasso_py/
├── src/picasso_py/
│   ├── __init__.py               # Public API exports
│   ├── __main__.py               # `python -m picasso_py` entry point
│   ├── core.py                   # Generalized 2D/3D N-channel PICASSO & lazy-binning engine
│   ├── metrics.py                # 2D/3D pixel_bin, quantize_signal, mutual_information
│   ├── preprocessing.py          # normalize_channels, remove_background, per_channel_norm
│   ├── io.py                     # Multi-page TIFF I/O and unmix_tiff
│   ├── volumes.py                # Out-of-core Imaris (.ims), HDF5, Zarr (v2/v3), TIFF streaming
│   ├── torch_backend.py          # Optional PyTorch CUDA batched histogram-MI & MINE backends
│   ├── visualization.py          # Composite RGB & convergence diagnostic plots
│   └── cli.py                    # Standalone CLI (`picasso-unmix`)
├── examples/
│   ├── three_color_unmixing.py   # Standalone 3-color demo (custom TIFF or synthetic fallback)
│   └── benchmark_backends.py     # CPU vs. CUDA Histogram-MI vs. CUDA MINE benchmark
├── docs/assets/                  # Visual comparison & convergence figures
├── tests/                        # Unit & integration test suite (pytest)
├── pyproject.toml
├── LICENSE                       # GNU GPL v3.0
└── README.md
```

## Testing

```bash
pytest -v --cov=picasso_py
```

---

## References & Attribution

If you use PICASSO in your research, please cite the original publication:

- **Original Paper:** Junyoung Seo, Yeonbo Sim, Jeewon Kim, Hyunwoo Kim, In Cho, Hoyeon Nam, Young-Gyu Yoon, and Jae-Byum Chang. *PICASSO allows ultra-multiplexed fluorescence imaging of spatially overlapping proteins without reference spectra measurements.* **Nature Communications** 13, 2475 (2022).
  - DOI: https://doi.org/10.1038/s41467-022-30168-z
  - PubMed Central: https://pmc.ncbi.nlm.nih.gov/articles/PMC9072354/
- **Original MATLAB Reference Code:** [NICALab/PICASSO](https://github.com/NICALab/PICASSO) (KAIST)
- **MINE Neural Estimation & Related Napari Plugin:**
  - Mohamed Ishmael Belghazi et al., *Mutual Information Neural Estimation* (ICML 2018), https://arxiv.org/abs/1801.04062
  - New York Genome Center Technology Innovation Lab, [nygctech/PICASSO](https://github.com/nygctech/PICASSO) (`napari-PICASSO`)

```bibtex
@article{seo2022picasso,
  title={PICASSO allows ultra-multiplexed fluorescence imaging of spatially overlapping proteins without reference spectra measurements},
  author={Seo, Junyoung and Sim, Yeonbo and Kim, Jeewon and Kim, Hyunwoo and Cho, In and Nam, Hoyeon and Yoon, Young-Gyu and Chang, Jae-Byum},
  journal={Nature Communications},
  volume={13},
  number={1},
  pages={2475},
  year={2022},
  doi={10.1038/s41467-022-30168-z},
  publisher={Nature Publishing Group UK London}
}
```

## License

Licensed under the GNU General Public License v3.0 ([LICENSE](LICENSE)), matching the original [`NICALab/PICASSO`](https://github.com/NICALab/PICASSO) release.
