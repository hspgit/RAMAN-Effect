# Residual Connections Are Not Required for 1D Bacterial Raman Spectra: A Controlled Clinical Benchmark

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](paper/overleaf/main.pdf)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![IEEE Format](https://img.shields.io/badge/Format-IEEE%20Transactions-blueviolet.svg)](paper/overleaf/main.tex)

Official codebase and publication repository for:
> **"Residual Connections Are Not Required for 1D Bacterial Raman Spectra: A Controlled Clinical Benchmark"**  
> *Preprint / Manuscript available in [`paper/overleaf/main.pdf`](paper/overleaf/main.pdf)*

---

## 🔬 Overview & Key Findings

Deep residual networks (ResNet) have become the de-facto standard across 2D computer vision and have been widely adopted for 1D spectroscopic classification. However, 1D vibrational spectra possess fundamentally distinct inductive biases: unlike 2D natural images characterized by spatial hierarchies and translation invariance, 1D Raman spectra consist of sharp, localized molecular vibrational peaks superimposed on slowly varying fluorescence backgrounds.

In this work, we conduct a strictly controlled empirical benchmark comparing **1D Plain Convolutional Neural Networks (Plain CNN)** against **1D Residual Networks (1D ResNet)** on the public 30-isolate bacterial Raman benchmark (60,000 reference spectra, 3,000 test spectra; Ho et al., *Nature Communications* 2019).

### 🏆 Benchmark & Single-Factor Ablation Highlights (3 Seeds: Mean ± SD)

| Architecture Variant | Convs | Shortcuts | Downsampling | Params | 30-Isolate Acc. (%) | Macro-F1 (%) | 8-Class Treatment Acc. (%) | MRSA Cond. Acc. (%) | MRSA Cond. ROC-AUC |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain 1D CNN (Baseline)** | 6 | No | AvgPool (k3, /3) | **40,446** | $83.9 \pm 0.3\%$ | $83.4 \pm 0.3\%$ | $96.8 \pm 0.1\%$ | **$89.6 \pm 1.1\%$** | **$0.969 \pm 0.005$** |
| **Plain CNN + Shortcuts (Run 2)** | 6+5p | Yes | AvgPool (k3, /3) | 51,830 | $82.6 \pm 0.4\%$ | $82.2 \pm 0.5\%$ | $97.0 \pm 0.2\%$ | $89.1 \pm 0.8\%$ | $0.965 \pm 0.002$ |
| **Plain CNN Strided (Run 3a)** | 6 | No | Stride-3 Conv | **40,446** | $83.8 \pm 0.6\%$ | $83.5 \pm 0.8\%$ | $97.0 \pm 0.2\%$ | $87.1 \pm 0.5\%$ | $0.949 \pm 0.006$ |
| **Plain CNN All-Conv (Run 3b)** | 11 | No | Learned Stride-3 Conv | 60,294 | **$84.2 \pm 1.3\%$** | **$83.8 \pm 1.4\%$** | **$97.1 \pm 0.2\%$** | $89.3 \pm 0.8\%$ | $0.967 \pm 0.003$ |
| **1D ResNet (Baseline)** | 17+3p | Yes | Stride-2 + MaxPool | 262,510 | $79.6 \pm 1.8\%$ | $79.2 \pm 1.8\%$ | $93.9 \pm 1.0\%$ | $84.1 \pm 4.2\%$ | $0.933 \pm 0.024$ |
| **1D ResNet w/o Shortcuts (Run 1)** | 17 | No | Stride-2 + MaxPool | 251,310 | $77.9 \pm 0.8\%$ | $77.7 \pm 0.7\%$ | $94.2 \pm 0.4\%$ | $85.0 \pm 1.9\%$ | $0.939 \pm 0.009$ |
| **1D ResNet + AvgPool (Run 4)** | 17+3p | Yes | AvgPool (/2) | 262,510 | $79.5 \pm 0.5\%$ | $79.4 \pm 0.6\%$ | $94.2 \pm 0.4\%$ | $86.1 \pm 0.6\%$ | $0.946 \pm 0.006$ |
| *Reference ResNet-25 (Ho et al.)* | *25* | *Yes* | *Stride-2 Conv* | *1,340,878* | *$82.2 \pm 0.3\%$* | *—* | *$97.0 \pm 0.3\%$* | *$89.1 \pm 0.1\%$ (binary)* | *$0.953$ (binary)* |

### 💡 Core Insights
1. **Depth-Dependent Effect of Residual Shortcuts**: Single-factor ablations reveal that removing shortcuts from the 17-layer 1D ResNet drops accuracy by $1.62\text{ pp}$ ($79.6\% \rightarrow 77.9\%$, pooled McNemar $p = 4.1 \times 10^{-5}$), whereas adding shortcuts to the 6-layer Plain CNN degrades accuracy by $1.29\text{ pp}$ ($83.9\% \rightarrow 82.6\%$, $p = 5.6 \times 10^{-5}$).
2. **Downsampling & Receptive Field vs. Shallow Backbone Hierarchy**: Replacing fixed average pooling with stride-3 convolutions (`legacy_cnn_strided`, cutting theoretical receptive field from $971 \rightarrow 729$) or learned stride-3 convolutions (`legacy_cnn_allconv`) alters accuracy by at most $0.32\text{ pp}$ ($p \ge 0.34$), and giving the 1D ResNet average pooling (`resnet_avgpool`) leaves its accuracy unchanged ($79.5\%$, $p = 0.91$). The $+4.33\text{ pp}$ lead of the Plain CNN is driven by its shallow 6-layer hierarchy and full-resolution first-layer extraction rather than pooling type.
3. **Second-Pass Pre-processing Ablation (Appendix A)**: On the released bacteria-ID spectra (which were already polynomial baseline-corrected), applying a second-pass chemometric pipeline (Whitaker--Hayes despiking, Savitzky--Golay polynomial smoothing, and ASPLS baseline correction) **reduces three-seed test accuracy from 83.89% ± 0.33% down to 74.78% ± 1.04%**.

---

## 📁 Repository Structure

```
.
├── paper/
│   ├── overleaf/              # 15-page IEEE manuscript
│   │   ├── main.tex           # LaTeX source code
│   │   ├── main.pdf           # Compiled publication PDF
│   │   ├── references.bib     # 47 fully verified BibTeX entries
│   │   └── figures/           # 9 publication-grade vector PDFs (no raster images)
│   ├── scripts/               # Publication figure generation scripts
│   │   ├── make_fig_spectra.py           # Fig. 1: Mean spectra with characteristic bands
│   │   ├── generate_vector_figures.py    # Fig. 5 & 9: 30-class confusion matrices & loss curves
│   │   ├── generate_treatment_heatmaps.py# Fig. 6: 8-class empiric treatment heatmaps
│   │   └── generate_missing_figures.py   # Fig. 7 & 8: MRSA ROC curves, SNR decay & FT gain
│   └── README.md              # Instructions for Overleaf compilation & figure reproduction
│
├── src/                       # Core modeling and evaluation framework
│   ├── model.py               # 1D ResNet, Transformer, and multi-scale architectures
│   ├── dataset.py             # RamanDataset loader with on-the-fly augmentation & caching
│   ├── engine.py              # Training loop with macro-F1, confusion matrix, & stats
│   ├── repro.py               # Deterministic seed fixing (CPU, GPU, MPS)
│   └── tools/                 # Ablation and statistical comparison runners
│
├── legacy_baseline/           # 6-layer Plain CNN architecture
├── docs/                      # Experimental analysis & benchmark documentation
├── scripts/                   # Utility and preprocessing visualization scripts
├── runs/                      # Reproducibility run manifests, metrics, and predictions
└── tests/                     # Core model unit tests
```

> *Note: Exploratory side projects (foundation model pretraining, webapp prototype, slide decks, and historical sprint archives) are preserved on the [`future-work`](../../tree/future-work) branch.*

---

## 🚀 Quickstart & Reproduction

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/hspgit/RAMAN-Effect.git
cd RAMAN-Effect

# Create and activate a Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Setup
Download the 30-isolate bacterial Raman dataset from [Ho et al. (2019)](https://doi.org/10.1038/s41467-019-12898-9) and place the numpy arrays in `data/`:
```bash
data/
├── X_reference.npy  # (60,000, 1000)
├── y_reference.npy  # (60,000,)
├── X_finetune.npy   # (3,000, 1000)
├── y_finetune.npy   # (3,000,)
├── X_test.npy       # (3,000, 1000)
└── y_test.npy       # (3,000,)
```

### 3. Training the Models

Train the 6-layer Plain CNN (Legacy Baseline) end-to-end across seeds 1, 2, and 3:
```bash
for s in 1 2 3; do
  python main.py --model-type legacy_cnn --pipeline minmax_only --epochs 100 --finetune-epochs 20 --val-split 0.33 --augment --seed $s
done
```

Train the matched 1D ResNet across seeds 1, 2, and 3:
```bash
for s in 1 2 3; do
  python main.py --model-type resnet --pipeline minmax_only --epochs 100 --finetune-epochs 20 --val-split 0.33 --augment --seed $s
done
```

### 4. Reproducing Paper Figures (100% Vector PDF)

All figures in the paper can be regenerated from the run manifests and checkpoints with:

```bash
# Fig. 1: Mean spectra with characteristic vibrational bands
python paper/scripts/make_fig_spectra.py

# Fig. 5 & 9: 30-class confusion matrices and training + validation loss curves
python paper/scripts/generate_vector_figures.py

# Fig. 6: 8-class empiric antibiotic treatment heatmaps
python paper/scripts/generate_treatment_heatmaps.py

# Fig. 7 & 8: MRSA vs. MSSA ROC curves, noise decay, and fine-tuning domain gain
python paper/scripts/generate_missing_figures.py
```
*Generated vector PDFs are written directly to [`paper/overleaf/figures/`](paper/overleaf/figures).*

### 5. Compiling the Paper Locally

```bash
cd paper/overleaf
latexmk -pdf -synctex=1 -interaction=nonstopmode main.tex
```

---

## 📖 Citation

If you find this work, benchmark, or codebase useful, please cite:

```bibtex
@article{raman_plain_cnn_benchmark2026,
  title   = {Residual Connections Are Not Required for 1D Bacterial {Raman} Spectra: A Controlled Clinical Benchmark},
  author  = {Pradhan, Hrishikesh Suresh and Jaimes, Amos and Siddhawar, K. and Olano, Edward M. and Brown, Nik Bear},
  journal = {arXiv preprint},
  year    = {2026}
}
```

---

## 🏛️ Project Background & Broader Context

*(Preserved from the foundational public health surveillance project)*

### Public Health Surveillance through AI-Driven Spectroscopy

Public health surveillance faces unprecedented challenges in the 21st century, from emerging infectious diseases to antimicrobial resistance and substance abuse monitoring. Traditional surveillance methods often suffer from limitations in reach, timeliness, and cost-effectiveness. The RAMAN Effect project integrates cutting-edge technologies: Surface-Enhanced Raman Spectroscopy (SERS), Wastewater-Based Epidemiology (WBE), and artificial intelligence.

This innovative approach leverages the capabilities of SERS to detect molecular markers at ultra-low concentrations in wastewater samples, providing unprecedented sensitivity and specificity in public health monitoring. By analyzing community wastewater, researchers can gather population-level health information without invasive individual testing, creating a comprehensive picture of community health status in real-time.
