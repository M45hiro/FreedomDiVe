# FreedomDiVe

**Official Implementation of *"FreedomDiVe: Task-free image fusion via marginal distribution-based diffusion variational estimation"*** — *Pattern Recognition*, Vol. 180, 114400, 2026

[![Pattern Recognition 2026](https://img.shields.io/badge/Pattern%20Recognition-2026-005599.svg)](https://doi.org/10.1016/j.patcog.2026.114400)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Methodology PDF](https://img.shields.io/badge/Methodology-PDF-b31b1b.svg)](docs/FreedomDiVe_Methodology_v3.pdf)

> **Updates & Release Status**
> - ✅ **Extended to the more general heteroscedastic Gaussianization formulation (`FreedomDiVe++`, v3.0)** — strictly subsuming the original homoscedastic formulation as a special case (Proposition A.1), while eliminating mean collapse, OOD latent variance collapse, and sensor-noise degradation across all fusion tasks with **zero training** and **zero task switches**.
> - 📄 **Complete Methodology & Proofs**: [docs/FreedomDiVe_Methodology_v3.pdf](docs/FreedomDiVe_Methodology_v3.pdf)
> - 📊 **Benchmark Tables & Visual Ablations**: [SOTA Comparison Table](docs/tables/table_sota_comparison.pdf) | [Leave-One-Out Ablation Table](docs/tables/table_ablation_study.pdf) | [Visual Ablation Figure](docs/tables/fig_ablation_visual.pdf)

---

## Overview

**FreedomDiVe** is a **training-free, task-free, zero-shot** universal image fusion framework powered solely by a frozen pretrained unconditional ImageNet $256 \times 256$ DDPM. Using **one single unified set of hyperparameters** (zero task-specific tuning or modality branches), it handles:

- **Infrared–Visible Image Fusion (IVF)** — e.g., RoadScene
- **Multi-Focus Image Fusion (MFF)** — e.g., Lytro
- **Multi-Exposure Image Fusion (MEF)** — e.g., MEFB
- **Noisy-Sensor Multi-Task Fusion** — automatic zero-shot denoising & natural-manifold restoration under thermal/low-light sensor corruption

### Theoretical Formulation

Rather than imposing task-specific heuristics in heterogeneous pixel spaces, FreedomDiVe embeds source images into a **shared Gaussian latent space** via forward diffusion, performs distribution-level variational fusion, and denoises back onto the natural image manifold (see [docs/FreedomDiVe_Methodology_v3.pdf](docs/FreedomDiVe_Methodology_v3.pdf) for full proofs and Algorithm 1):

1. **Stage 1 — Heteroscedastic Gaussian-Latent KL Barycenter & Bayesian Uncertainty**:
   Models each source observation with a task-free local precision (inverse variance) field $\Lambda_u(x), \Lambda_v(x) \succ 0$ derived from noise-thresholded multi-scale Fisher structural energy, regional saliency, and dual dynamic-range reliability. Computing the exact KL barycenter across an edge-guided full-depth Laplacian pyramid yields a halo-free variational anchor $m^\star$, while the heteroscedastic mixture variance + universal Donoho–Johnstone MAD noise estimator naturally expose a **Bayesian Uncertainty Map** $U(x) \in [0, 1]$.
2. **Stage 2 — Uncertainty-Guided Pixelwise Variance-Preserving Diffusion**:
   Derives a spatially adaptive tempered Product-of-Experts (PoE) conditional score:
   $$\epsilon_{\text{cond}}(x_t^\star, t) = \Omega_t(x) \odot \epsilon_\theta(x_t^\star, t) + \big(1 - \Omega_t(x)\big) \odot \epsilon_{\text{src}}(x_t^\star, t), \qquad \epsilon_{\text{src}}(x_t^\star, t) = \frac{x_t^\star - \sqrt{\bar\alpha_t}\,m^\star}{\sqrt{1 - \bar\alpha_t}}$$
   with pixelwise **Variance-Preserving Coupled-Noise NCL** guaranteeing $\operatorname{Var}(\text{noise in } x_t^\star(x)) \equiv 1 - \bar\alpha_t$ strictly at every pixel and timestep, noise-adaptive mid-manifold initialization $t_{\text{start}}^{\text{eff}}$, and uncertainty-masked Free-Manifold Release. Setting uniform scalar precisions ($\Lambda_u = \Lambda_v = \sigma^{-2}I$) and constant $\Omega_t \equiv \frac{1}{3}\mathbf{1}$ recovers the original homoscedastic formulation identically (`FreedomDiVeBase`).
3. **Stage 3 — Confidence-Gated Residual Multi-Scale De-Gaussianization & Harmonization**:
   Restores strictly the missing sub-256px high-frequency residual $(D_{\text{target}}^{(k)} - D_{\text{diff}}^{(k)})$ modulated by Donoho BayesShrink soft-thresholding (exact identity on clean images) and Bayesian confidence gating $G_{\text{conf}}(x)$, followed by non-destructive RMS-aware soft contrast harmonization and noise-adaptive YCbCr precision chrominance reconstruction.

---

## Qualitative Results

All results below are produced with **one single unified set of hyperparameters** (`ddim_steps=20`, zero training, zero task switches).

### RoadScene — Infrared–Visible Fusion

| | `FLIR_08865` | `FLIR_09437` | `FLIR_06430` | `FLIR_04688` |
| :---: | :---: | :---: | :---: | :---: |
| **Infrared** | ![](docs/assets/roadscene/FLIR_08865_src1.jpg) | ![](docs/assets/roadscene/FLIR_09437_src1.jpg) | ![](docs/assets/roadscene/FLIR_06430_src1.jpg) | ![](docs/assets/roadscene/FLIR_04688_src1.jpg) |
| **Visible** | ![](docs/assets/roadscene/FLIR_08865_src2.jpg) | ![](docs/assets/roadscene/FLIR_09437_src2.jpg) | ![](docs/assets/roadscene/FLIR_06430_src2.jpg) | ![](docs/assets/roadscene/FLIR_04688_src2.jpg) |
| **FreedomDiVe** | ![](docs/assets/roadscene/FLIR_08865_fused.jpg) | ![](docs/assets/roadscene/FLIR_09437_fused.jpg) | ![](docs/assets/roadscene/FLIR_06430_fused.jpg) | ![](docs/assets/roadscene/FLIR_04688_fused.jpg) |

### Lytro-Color — Multi-Focus Fusion

| | `lytro-06` | `lytro-12` | `lytro-14` | `lytro-19` |
| :---: | :---: | :---: | :---: | :---: |
| **Near-Focus** | ![](docs/assets/lytro_color/lytro-06_src1.jpg) | ![](docs/assets/lytro_color/lytro-12_src1.jpg) | ![](docs/assets/lytro_color/lytro-14_src1.jpg) | ![](docs/assets/lytro_color/lytro-19_src1.jpg) |
| **Far-Focus** | ![](docs/assets/lytro_color/lytro-06_src2.jpg) | ![](docs/assets/lytro_color/lytro-12_src2.jpg) | ![](docs/assets/lytro_color/lytro-14_src2.jpg) | ![](docs/assets/lytro_color/lytro-19_src2.jpg) |
| **FreedomDiVe** | ![](docs/assets/lytro_color/lytro-06_fused.jpg) | ![](docs/assets/lytro_color/lytro-12_fused.jpg) | ![](docs/assets/lytro_color/lytro-14_fused.jpg) | ![](docs/assets/lytro_color/lytro-19_fused.jpg) |

### MEFB — Multi-Exposure Fusion

| | `Balloons` | `Venice` | `Room` | `Kluki` |
| :---: | :---: | :---: | :---: | :---: |
| **Under-Exposed** | ![](docs/assets/mefb/Balloons_src1.jpg) | ![](docs/assets/mefb/Venice_src1.jpg) | ![](docs/assets/mefb/Room_src1.jpg) | ![](docs/assets/mefb/Kluki_src1.jpg) |
| **Over-Exposed** | ![](docs/assets/mefb/Balloons_src2.jpg) | ![](docs/assets/mefb/Venice_src2.jpg) | ![](docs/assets/mefb/Room_src2.jpg) | ![](docs/assets/mefb/Kluki_src2.jpg) |
| **FreedomDiVe** | ![](docs/assets/mefb/Balloons_fused.jpg) | ![](docs/assets/mefb/Venice_fused.jpg) | ![](docs/assets/mefb/Room_fused.jpg) | ![](docs/assets/mefb/Kluki_fused.jpg) |

---

## Repository Structure

```text
FreedomDiVe/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── docs/
│   ├── FreedomDiVe_Methodology_v3.pdf       # Full methodology, theorems, proofs & Algorithm 1
│   ├── assets/                              # Qualitative fusion gallery (RoadScene, Lytro, MEFB)
│   └── tables/
│       ├── table_sota_comparison.pdf        # Quantitative SOTA comparison (PDF & .tex)
│       ├── table_ablation_study.pdf         # Clean + Noisy leave-one-out ablation (PDF & .tex)
│       └── fig_ablation_visual.pdf          # Multi-scene visual ablation with zoomed crops
├── src/freedomdive/
│   ├── __init__.py                          # Public API exports (v3.0.0)
│   ├── core.py                              # FreedomDiVe (heteroscedastic) & FreedomDiVeBase (homoscedastic)
│   ├── precision.py                         # Local precision, guided pyramid KL barycenter, Bayesian uncertainty
│   ├── degauss.py                           # Confidence-gated BayesShrink RM-DeGauss, RMS contrast & chroma
│   ├── unet.py                              # Frozen pretrained ADM 256x256 unconditional DDPM UNet
│   ├── datasets.py                          # Benchmark pair loaders & alignment utilities
│   └── metrics.py                           # Standard fusion metrics (SCD, AG, EN, SD, SF, Qabf, MI, VIFF, CF, PSNR)
├── scripts/
│   ├── setup_env.sh                         # One-command Conda/venv environment setup
│   ├── download_model.py                    # Download frozen OpenAI ADM 256x256 DDPM checkpoint
│   ├── download_datasets.py                 # Download & verify Lytro-Color, MEFB, RoadScene benchmarks
│   ├── fuse.py                              # Single-pair & batch zero-shot inference CLI
│   ├── evaluate.py                          # Clean & noisy quantitative evaluation CLI
│   ├── run_ablation.py                      # Multi-GPU leave-one-out ablation suite (clean + noisy)
│   └── generate_tables_pdf.py               # Reproduce publication-grade tables & visual figures
└── tests/
    └── test_freedomdive.py                  # Mathematical invariant & end-to-end unit tests
```

---

## Installation & Environment Setup

Run the automated setup script (creates a Conda environment `freedomdive` with PyTorch, installs dependencies and the editable package, and verifies all unit tests):

```bash
git clone https://github.com/M45hiro/FreedomDiVe.git
cd FreedomDiVe

# Default: Conda env 'freedomdive' with PyTorch CUDA 12.1
bash scripts/setup_env.sh

# Optional: custom environment name and CUDA tag (e.g., cu118 or cpu)
bash scripts/setup_env.sh freedomdive cu118
```

Or install manually into an existing Python $\ge 3.8$ / PyTorch $\ge 2.0$ environment:

```bash
pip install -r requirements.txt
pip install -e .
python tests/test_freedomdive.py
```

---

## Pretrained Checkpoint & Benchmark Datasets

### 1. Download Frozen Pretrained DDPM Checkpoint

FreedomDiVe requires only the official frozen OpenAI unconditional ImageNet $256 \times 256$ ADM DDPM (`256x256_diffusion_uncond.pt`, ~2.2 GB):

```bash
python scripts/download_model.py
# Optional HTTP/HTTPS proxy:
python scripts/download_model.py --proxy http://127.0.0.1:7890
```

This saves the checkpoint to `pretrained/256x256_diffusion_uncond.pt`.

### 2. Download Standard Benchmark Datasets

Download and organize **Lytro-Color** (20 MFF pairs), **MEFB** (22 MEF pairs), and **RoadScene** (52 IVF pairs) into `data_bench/`:

```bash
python scripts/download_datasets.py --dataset all
# Or download a single benchmark:
python scripts/download_datasets.py --dataset roadscene --roadscene_limit 52
# Verify local dataset structure:
python scripts/download_datasets.py --verify
```

Expected layout under `data_bench/`:
```text
data_bench/
├── lytro_color/   # lytro-01-A.jpg, lytro-01-B.jpg, ...
├── mefb/          # <scene>_A.{jpg,png}, <scene>_B.{jpg,png}, ...
└── roadscene/     # <name>_IR.jpg, <name>_VIS.jpg, ...
```

---

## Quick Start: Inference

### Single Image Pair

```bash
python scripts/fuse.py \
    --source1 data_bench/roadscene/FLIR_08865_IR.jpg \
    --source2 data_bench/roadscene/FLIR_08865_VIS.jpg \
    --output outputs/FLIR_08865_fused.png
```

### Batch Inference

```bash
# Run on a standard benchmark dataset
python scripts/fuse.py --dataset lytro_color --out_dir outputs/lytro_color

# Run on two aligned directories with matching filenames
python scripts/fuse.py --dir_a path/to/sourceA --dir_b path/to/sourceB --out_dir outputs/custom
```

### Python API

```python
import torch
from freedomdive import FreedomDiVe, create_adm_unet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = create_adm_unet("pretrained/256x256_diffusion_uncond.pt", device=device)
engine = FreedomDiVe(model, device=device)  # Unified v3.0 defaults (Methodology Table 1)

# u, v: aligned RGB tensors of arbitrary resolution [B, 3, H, W] in [-1, 1]
fused = engine.fuse(u, v)
```

---

## Evaluation & Reproducing Paper Tables

### Quantitative Evaluation

```bash
# Evaluate across all 3 clean benchmarks (Lytro-Color, MEFB, RoadScene)
python scripts/evaluate.py --dataset all --save_dir outputs/eval_clean

# Noisy-sensor stress test (additive Gaussian noise sigma = 25/255 on both sources)
python scripts/evaluate.py --dataset all --noisy_sigma 25.0 --save_dir outputs/eval_noisy

# Evaluate pre-computed fused images in an existing directory
python scripts/evaluate.py --dataset lytro_color --fused_dir outputs/lytro_color
```

### Leave-One-Out Ablation & PDF Table/Figure Generation

```bash
# Run full 9-variant clean + noisy leave-one-out ablation (auto-parallelized across GPUs)
python scripts/run_ablation.py --outdir experiments/ablation_v3

# Regenerate SOTA table, Clean+Noisy ablation tables, and 2-page visual comparison PDF
python scripts/generate_tables_pdf.py
```

---

## Benchmark Summary

### Clean Standard Benchmarks

Evaluated across all three standard benchmarks with unified hyperparameters (`ddim_steps=20`, zero task switches):

| Dataset | Task | Pairs | SCD ↑ | AG ↑ | EN ↑ | SD ↑ | SF ↑ | Qabf ↑ | VIFF ↑ | CF ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Lytro-Color** | MFF (520×520) | 20 | 0.514 | 7.27 | 7.52 | 56.60 | 17.56 | 0.7394 | 0.6414 | 61.7 |
| **MEFB** | MEF (≤1024px) | 22 | 0.484 | **9.51** | **7.27** | 51.94 | 22.47 | 0.8103 | 0.9119 | 42.8 |
| **RoadScene** | IVF (500px) | 52 | 1.591 | 6.31 | 7.16 | 41.73 | 14.33 | 0.5937 | 0.4309 | 22.9 |

### Noisy-Sensor Leave-One-Out Highlights

Evaluated under additive Gaussian sensor noise ($\sigma = 25/255$) against clean full-model references:

| Variant | Lytro PSNR ↑ / Noise ↓ | MEFB PSNR ↑ / Noise ↓ | RoadScene PSNR ↑ / Qabf ↑ / Noise ↓ |
|---|---:|---:|---:|
| w/o Uncertainty Guidance | 22.44 dB / 13.34 | 20.64 dB / 16.79 | 20.88 dB / 0.2658 / 16.47 |
| w/o VP-Coupling | 25.30 dB / 0.50 | 25.46 dB / 1.72 | 25.32 dB / 0.1565 / 0.76 |
| w/o Diffusion Prior *(unconfounded)* | 27.40 dB / 2.37 | 25.22 dB / 4.09 | 26.12 dB / 0.2796 / 4.09 |
| **FreedomDiVe (Full, Heteroscedastic)** | **27.93 dB** / **1.57** | **25.62 dB** / **3.40** | **26.88 dB** / **0.2836** / **2.85** |

See [docs/tables/table_sota_comparison.pdf](docs/tables/table_sota_comparison.pdf), [docs/tables/table_ablation_study.pdf](docs/tables/table_ablation_study.pdf), and [docs/tables/fig_ablation_visual.pdf](docs/tables/fig_ablation_visual.pdf) for complete SOTA baselines, full 9-variant ablations, and visual comparisons.

---

## Citation

If you find this work or codebase useful in your research, please cite:

```bibtex
@article{gui2026freedomdive,
  title     = {FreedomDiVe: Task-free image fusion via marginal distribution-based diffusion variational estimation},
  author    = {Gui, Zihan and Huang, He and Yang, Guangyi and Liu, Jun and Ma, Jun and He, Wei},
  journal   = {Pattern Recognition},
  volume    = {180},
  pages     = {114400},
  year      = {2026},
  publisher = {Elsevier},
  doi       = {10.1016/j.patcog.2026.114400}
}
```

## License

This project is released under the [MIT License](LICENSE).
