# Controlled Architectural Ablation Study: Residual Shortcuts vs. Downsampling in 1D Bacterial Raman Spectroscopy

This document records **why** we designed the single-factor architectural ablation experiments (addressing Reviewer Feedback §3.2 in [`paper/feedback/01.md`](../paper/feedback/01.md)), **what** we implemented in the codebase, and **what we found** across all **21 canonical training runs** (7 architectures $\times$ 3 independent random seeds), combining the shortcut-control runs from `main` with the downsampling/receptive-field control runs and saved test logits from `amosj`.

---

## 1. Why We Did This (Motivation & Problem Statement)

In our baseline benchmark on the 30-isolate `bacteria-ID` dataset (60,000 reference spectra at 1 s exposure; 3,000 fine-tuning and 3,000 test spectra at 2 s exposure), our 6-layer **Plain 1D CNN** (`legacy_cnn`, 40,446 parameters) outperformed our 17-layer **1D ResNet** (`resnet`, 262,510 parameters) by **$+4.33 \pm 1.72$ percentage points** ($83.89 \pm 0.33\%$ vs. $79.56 \pm 1.78\%$).

However, as noted in Section III-C of the manuscript and highlighted in [`paper/feedback/01.md`](../paper/feedback/01.md) (§3.2), the baseline Plain CNN and 1D ResNet differ in **several architectural factors simultaneously**:
1. **Residual shortcut connections** (none vs. 5 identity + 3 projection shortcuts)
2. **Network depth & capacity** (6 convolutions / 40.4k parameters vs. 17 main-path convolutions / 262.5k parameters)
3. **Downsampling mechanism** (5 stages of fixed `AvgPool1d(kernel=3, stride=3)` vs. strided convolutions `stride=2` + `MaxPool1d`)
4. **Theoretical receptive field** (971 points / 878 clipped vs. 435 points)

Without single-factor ablation controls holding the parent backbone fixed, one cannot causally determine whether the Plain CNN's advantage comes from **omitting residual shortcuts**, from **average-pooling downsampling**, from its **receptive field**, or from its **shallow 6-layer backbone design**.

To answer the paper's central question (*"Do Residual Connections Matter?"*) and test the downsampling and receptive-field hypotheses rigorously, we implemented and trained **five single-factor control architectures** under the exact same canonical protocol.

---

## 2. What We Did (Implementation & Experimental Protocol)

### 2.1 The Five Control Architectures

All models are implemented in [`src/model.py`](../src/model.py) and [`legacy_baseline/model.py`](../legacy_baseline/model.py), verified by [`tests/test_ablation_models.py`](../tests/test_ablation_models.py), and exposed via `--model-type` in [`main.py`](../main.py):

1. **1D ResNet Without Shortcuts (`resnet_no_shortcuts` — Control 1, [`src/model.py`](../src/model.py))**:
   - **What changed:** Removed all 5 identity shortcuts and 3 $1{\times}1$ projection shortcuts from the 17-layer 1D ResNet (`use_shortcuts=False`), yielding a plain 17-layer convolutional network.
   - **Held fixed:** Exact same stem (`Conv1d(k=7, s=2)` + `BN` + `ReLU` + `MaxPool1d(k=3, s=2)`), 4 stages of 2 blocks (`16, 32, 64, 128` channels), stride-2 convolutions, pre-ReLU BatchNorm placement, feature lengths (`500 -> 250 -> 250 -> 125 -> 63 -> 32`), and classifier head (`GAP -> FC 128 -> ReLU -> Dropout 0.4 -> FC 30`).
   - **Parameters:** `251,310` (vs. `262,510` for `resnet`).

2. **Plain 1D CNN With Residual Shortcuts (`legacy_cnn_shortcuts` — Control 2, [`legacy_baseline/model.py`](../legacy_baseline/model.py))**:
   - **What changed:** Added residual shortcut connections around each of the 6 convolutional blocks of the Plain CNN prior to average pooling. Block 4 (`32 -> 32` channels) uses an identity shortcut; channel-changing blocks 1, 2, 3, 5, and 6 use a $1{\times}1$ projection convolution + BatchNorm.
   - **Held fixed:** Exact same 6-layer depth, channel widths (`8, 16, 32, 32, 64, 128`), kernel size (`3`), post-ReLU BatchNorm placement, `AvgPool1d(k=3, s=3)` downsampling, feature lengths (`333 -> 111 -> 37 -> 12 -> 4`), receptive field (`971` theoretical / `878` clipped), and classifier head (`GAP -> Dropout 0.3 -> FC 30`).
   - **Parameters:** `51,830` (vs. `40,446` for `legacy_cnn`).

3. **Plain 1D CNN With Stride-3 Convolutions (`legacy_cnn_strided` — Control 3a, [`legacy_baseline/model.py`](../legacy_baseline/model.py))**:
   - **What changed:** Removed `AvgPool1d(k=3, s=3)` from blocks 1–5 and made the existing block convolutions `stride=3` (`Conv1d(k=3, s=3, padding=0)`), following the Strided-CNN construction of Springenberg *et al.* (2015).
   - **Held fixed:** Exact same 6-layer depth, channel widths (`8, 16, 32, 32, 64, 128`), no shortcuts, feature lengths (`333 -> 111 -> 37 -> 12 -> 4`), post-ReLU BatchNorm placement, classifier head, and exact same trainable parameter count (`40,446`), while reducing theoretical receptive field from `971` to `729` points.

4. **Plain 1D CNN With Learned Stride-3 Pool Convolutions (`legacy_cnn_allconv` — Control 3b, [`legacy_baseline/model.py`](../legacy_baseline/model.py))**:
   - **What changed:** Kept the 6 stride-1 convolutions intact and replaced each of the 5 `AvgPool1d(k=3, s=3)` layers with a learned `Conv1d(c, c, k=3, s=3) -> ReLU -> BatchNorm1d(c)` (11 convolutions total), following the All-CNN construction of Springenberg *et al.* (2015).
   - **Held fixed:** Exact same feature lengths (`333 -> 111 -> 37 -> 12 -> 4`), no shortcuts, and theoretical receptive field (`971` points / `878` clipped), separating learned vs. fixed downsampling while holding receptive field constant.
   - **Parameters:** `60,294` (vs. `40,446` for `legacy_cnn`).

5. **1D ResNet With Average-Pool Downsampling (`resnet_avgpool` — Control 4, [`src/model.py`](../src/model.py))**:
   - **What changed:** Replaced every decimation in the 1D ResNet with average pooling (`avgpool_down=True`): every stride-2 convolution (stem and first block of stages 2–4) becomes a stride-1 convolution followed by `AvgPool1d(2, 2, ceil_mode=True)`; stem `MaxPool1d(3, 2, 1)` becomes `AvgPool1d(3, 2, 1, count_include_pad=False)`; and each projection shortcut becomes `AvgPool1d(2, 2, ceil_mode=True) -> 1x1 Conv1d -> BatchNorm1d`.
   - **Held fixed:** Exact same 17-layer depth, stage widths (`16, 32, 64, 128`), residual shortcuts, feature map lengths (`500 -> 250 -> 250 -> 125 -> 63 -> 32`), classifier head, and exact same trainable parameter count (`262,510`).

### 2.2 Training & Evaluation Protocol

Every architecture was trained and evaluated across **three independent random seeds (`seeds 1, 2, 3`)** using the canonical `minmax_only` pipeline:
- **Input representation:** Per-spectrum `[0, 1]` min–max normalization via RamanSPy (`minmax_only`).
- **Pre-training:** 60,000 reference spectra (1 s exposure), seeded 67%/33% train/validation split (40,200 train / 19,800 val), Adam ($\text{lr}=10^{-3}$, weight decay $0.01$), cosine annealing ($T_{\max}=100$), early stopping on validation loss (patience 10, best weights restored), on-the-fly physical augmentation (random circular shift $\in [-5, 5]$ points, Gaussian noise $\sigma=0.01$, random multiplicative scale $\in [0.95, 1.05]$).
- **Fine-tuning:** 3,000 fine-tuning spectra (100 per isolate, 2 s exposure), 20 epochs, Adam ($\text{lr}=10^{-4}$, no weight decay), cosine annealing ($T_{\max}=20$), all layers updated.
- **Evaluation:** Single pass on the held-out 3,000-spectrum test set (100 per isolate, 2 s exposure). Every run directory stores `manifest.json`, `metrics.json`, `test_y_true.npy`, `test_y_pred.npy`, and `test_logits.npy` (full $3000 \times 30$ unnormalized logits for multi-seed ROC-AUC analysis).

---

## 3. What We Got (Empirical Results & Statistical Analysis)

### 3.1 Master 7-Architecture Comparison Table (3 Seeds: Mean $\pm$ SD)

| Architecture Variant | CLI `--model-type` | Convs | Shortcuts | Downsampling | RF ( Clip / Theor ) | Params | 30-Isolate Acc. (%) | Macro-F1 (%) | 8-Class Treatment Acc. (%) | MRSA Uncond. Acc. (%) | MRSA Cond. Acc. (%) | MRSA Cond. ROC-AUC |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain 1D CNN (Baseline)** | `legacy_cnn` | 6 | No | AvgPool (k3, /3) | 878 / 971 | 40,446 | $83.89 \pm 0.33$ | $83.37 \pm 0.31$ | $96.78 \pm 0.13$ | $84.20 \pm 1.56$ | **$89.60 \pm 1.11$** | **$0.969 \pm 0.005$** |
| **Plain CNN + Shortcuts (Run 2)** | `legacy_cnn_shortcuts` | 6 (+5p) | Yes | AvgPool (k3, /3) | 878 / 971 | 51,830 | $82.60 \pm 0.44$ | $82.17 \pm 0.49$ | $97.00 \pm 0.22$ | $83.27 \pm 0.81$ | $89.13 \pm 0.81$ | $0.965 \pm 0.002$ |
| **Plain CNN Strided (Run 3a)** | `legacy_cnn_strided` | 6 | No | Stride-3 Conv | 729 / 729 | 40,446 | $83.79 \pm 0.57$ | $83.48 \pm 0.76$ | $96.98 \pm 0.22$ | $83.00 \pm 1.91$ | $87.13 \pm 0.46$ | $0.949 \pm 0.006$ |
| **Plain CNN All-Conv (Run 3b)** | `legacy_cnn_allconv` | 11 | No | Learned Stride-3 Conv | 878 / 971 | 60,294 | **$84.21 \pm 1.33$** | **$83.81 \pm 1.40$** | **$97.10 \pm 0.20$** | **$84.67 \pm 1.10$** | $89.33 \pm 0.76$ | $0.967 \pm 0.003$ |
| **1D ResNet (Baseline)** | `resnet` | 17 (+3p) | Yes | Stride-2 Conv + MaxPool | 431 / 435 | 262,510 | $79.56 \pm 1.78$ | $79.24 \pm 1.83$ | $93.86 \pm 1.03$ | $79.33 \pm 3.72$ | $84.07 \pm 4.24$ | $0.933 \pm 0.024$ |
| **1D ResNet w/o Shortcuts (Run 1)** | `resnet_no_shortcuts` | 17 | No | Stride-2 Conv + MaxPool | 431 / 435 | 251,310 | $77.93 \pm 0.82$ | $77.66 \pm 0.73$ | $94.23 \pm 0.41$ | $78.33 \pm 1.80$ | $85.00 \pm 1.91$ | $0.939 \pm 0.009$ |
| **1D ResNet + AvgPool (Run 4)** | `resnet_avgpool` | 17 (+3p) | Yes | AvgPool (/2) | 464 / 464 | 262,510 | $79.50 \pm 0.49$ | $79.35 \pm 0.57$ | $94.23 \pm 0.38$ | $79.67 \pm 0.83$ | $86.13 \pm 0.64$ | $0.946 \pm 0.006$ |

*(Note: "MRSA Uncond. Acc." evaluates whether the 30-way argmax predicts MRSA 1 or 2 across the 500 S. aureus test spectra; "MRSA Cond. Acc." and "MRSA Cond. ROC-AUC" evaluate the conditional score $s = P(\text{MRSA}) / (P(\text{MRSA}) + P(\text{MSSA}))$ given S. aureus at threshold $0.5$.)*

---

### 3.2 Per-Seed Breakdown (30-Isolate Test Accuracy & Macro-F1)

| Architecture Variant | Seed 1 Acc. (F1) | Seed 2 Acc. (F1) | Seed 3 Acc. (F1) | 3-Seed Mean $\pm$ SD Acc. | 3-Seed Mean $\pm$ SD F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`legacy_cnn`** | $83.57\%$ ($83.15\%$) | $84.23\%$ ($83.72\%$) | $83.87\%$ ($83.24\%$) | $83.89 \pm 0.33\%$ | $83.37 \pm 0.31\%$ |
| **`legacy_cnn_shortcuts`** | $82.10\%$ ($81.61\%$) | $82.90\%$ ($82.49\%$) | $82.80\%$ ($82.40\%$) | $82.60 \pm 0.44\%$ | $82.17 \pm 0.49\%$ |
| **`legacy_cnn_strided`** | $84.17\%$ ($83.85\%$) | $83.13\%$ ($82.60\%$) | $84.07\%$ ($83.99\%$) | $83.79 \pm 0.57\%$ | $83.48 \pm 0.76\%$ |
| **`legacy_cnn_allconv`** | $84.00\%$ ($83.59\%$) | $83.00\%$ ($82.53\%$) | $85.63\%$ ($85.32\%$) | **$84.21 \pm 1.33\%$** | **$83.81 \pm 1.40\%$** |
| **`resnet`** | $78.00\%$ ($77.56\%$) | $79.17\%$ ($78.97\%$) | $81.50\%$ ($81.18\%$) | $79.56 \pm 1.78\%$ | $79.24 \pm 1.83\%$ |
| **`resnet_no_shortcuts`** | $78.87\%$ ($78.50\%$) | $77.33\%$ ($77.23\%$) | $77.60\%$ ($77.25\%$) | $77.93 \pm 0.82\%$ | $77.66 \pm 0.73\%$ |
| **`resnet_avgpool`** | $80.07\%$ ($80.01\%$) | $79.17\%$ ($78.98\%$) | $79.27\%$ ($79.07\%$) | $79.50 \pm 0.49\%$ | $79.35 \pm 0.57\%$ |

---

### 3.3 Paired Statistical Comparisons (Per-Seed & Pooled McNemar Tests)

| Comparison ($B$ vs. $A$) | Factor Isolated | Mean $\Delta$ Acc. (%) | Seed 1 $\Delta$ ($p$-val) | Seed 2 $\Delta$ ($p$-val) | Seed 3 $\Delta$ ($p$-val) | Pooled Discordant ($A$-only / $B$-only) | Pooled McNemar $\chi^2$ ($p$-value) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`legacy_cnn_shortcuts` vs. `legacy_cnn`** | Adding shortcuts to 6-layer CNN | **$-1.29 \pm 0.20\%$** | $-1.47\%$ ($0.0116$) | $-1.33\%$ ($0.0152$) | $-1.07\%$ ($0.0573$) | $465$ / $349$ | $\chi^2 = 16.25$ ($p = 5.56 \times 10^{-5}$) |
| **`resnet_no_shortcuts` vs. `resnet`** | Removing shortcuts from 17-layer ResNet | **$-1.62 \pm 2.39\%$** | $+0.87\%$ ($0.203$) | $-1.83\%$ ($0.0095$) | $-3.90\%$ ($2.14 \times 10^{-8}$) | $697$ / $551$ | $\chi^2 = 16.85$ ($p = 4.05 \times 10^{-5}$) |
| **`legacy_cnn_strided` vs. `legacy_cnn`** | Stride-3 conv (RF 729) vs. AvgPool (RF 971) | **$-0.10 \pm 0.89\%$** | $+0.60\%$ ($0.330$) | $-1.10\%$ ($0.0624$) | $+0.20\%$ ($0.782$) | $467$ / $458$ | $\chi^2 = 0.07$ ($p = 0.793$, NS) |
| **`legacy_cnn_allconv` vs. `legacy_cnn`** | Learned stride-3 conv (RF 971) vs. AvgPool | **$+0.32 \pm 1.50\%$** | $+0.43\%$ ($0.486$) | $-1.23\%$ ($0.0311$) | $+1.77\%$ ($0.0024$) | $420$ / $449$ | $\chi^2 = 0.90$ ($p = 0.342$, NS) |
| **`resnet_avgpool` vs. `resnet`** | AvgPool vs. Strided/MaxPool in 17-layer ResNet | **$-0.06 \pm 2.15\%$** | $+2.07\%$ ($0.0020$) | $+0.00\%$ ($0.960$) | $-2.23\%$ ($7.45 \times 10^{-4}$) | $584$ / $579$ | $\chi^2 = 0.01$ ($p = 0.907$, NS) |
| **`legacy_cnn` vs. `resnet_no_shortcuts`** | 6-layer vs. 17-layer (both without shortcuts) | **$+5.96 \pm 1.13\%$** | $+4.70\%$ ($4.78 \times 10^{-11}$) | $+6.90\%$ ($4.85 \times 10^{-21}$) | $+6.27\%$ ($8.39 \times 10^{-19}$) | $421$ / $957$ | $\chi^2 = 207.71$ ($p = 4.34 \times 10^{-47}$) |
| **`legacy_cnn_shortcuts` vs. `resnet`** | 6-layer vs. 17-layer (both with shortcuts) | **$+3.04 \pm 1.52\%$** | $+4.10\%$ ($3.45 \times 10^{-8}$) | $+3.73\%$ ($1.57 \times 10^{-7}$) | $+1.30\%$ ($0.0666$) | $546$ / $820$ | $\chi^2 = 54.56$ ($p = 1.51 \times 10^{-13}$) |

---

## 4. Key Scientific Conclusions for the Paper

1. **Do Residual Shortcuts Matter? Yes—Their Effect Reverses with Depth:**
   - **In the 17-layer ResNet backbone (`resnet` vs. `resnet_no_shortcuts`):** Residual shortcuts provide a significant $+1.62\text{ pp}$ accuracy gain ($77.93\% \rightarrow 79.56\%$, pooled McNemar $p = 4.05 \times 10^{-5}$), confirming that skip connections mitigate optimization degradation in deeper 1D stacks.
   - **In the 6-layer Plain CNN backbone (`legacy_cnn` vs. `legacy_cnn_shortcuts`):** Adding residual shortcuts actively degrades fine-grained 30-isolate accuracy on every single seed by **$-1.29 \pm 0.20\text{ pp}$** ($83.89\% \rightarrow 82.60\%$, pooled McNemar $p = 5.56 \times 10^{-5}$).

2. **Average Pooling and Receptive-Field Expansion Do Not Explain the 4.3-Point Gap:**
   - Replacing average pooling in the 6-layer CNN with stride-3 convolutions (`legacy_cnn_strided`, cutting theoretical RF from 971 to 729) or with learned stride-3 convolutions (`legacy_cnn_allconv`, keeping RF at 971) produces no statistically significant change ($\Delta = -0.10\text{ pp}, p = 0.793$ and $\Delta = +0.32\text{ pp}, p = 0.342$).
   - Conversely, replacing strided convolutions and max pooling with average pooling in the 17-layer ResNet (`resnet_avgpool`) leaves mean accuracy unchanged ($79.50 \pm 0.49\%$ vs. $79.56 \pm 1.78\%$, $\Delta = -0.06\text{ pp}, p = 0.907$), though it markedly tightens inter-seed variance (SD $1.78\% \rightarrow 0.49\%$).
   - Under simulated Gaussian noise ($\sigma = 0.10, \text{SNR} \approx 1.1$), `legacy_cnn_strided` (no average pooling) retains $67.5 \pm 1.6\%$ accuracy vs. $61.5 \pm 2.0\%$ for `legacy_cnn`, and `resnet_avgpool` ($55.8 \pm 2.3\%$) matches `resnet` ($54.4 \pm 2.1\%$), refuting the hypothesis that fixed average pooling is the source of the plain CNN's noise resilience.

3. **Compact 6-Layer Architecture Dominates Deep 17-Layer Stacking:**
   - Holding shortcuts fixed, the 6-layer backbone outperforms the 17-layer backbone by **$+5.96 \pm 1.13\text{ pp}$ without shortcuts** ($83.89\%$ vs. $77.93\%$, $p = 4.34 \times 10^{-47}$) and by **$+3.04 \pm 1.52\text{ pp}$ with shortcuts** ($82.60\%$ vs. $79.56\%$, $p = 1.51 \times 10^{-13}$).
   - Combined with the pre-training loss trajectories (Fig. 9), where the 17-layer ResNet exhibits *higher* training and validation loss than the 6-layer CNN across all 100 epochs (including when evaluated in clean `eval()` mode without augmentation/dropout: clean train loss $0.273$ vs. $0.144$), the performance gap is an **optimization and architectural inductive-bias effect** rather than training-set overfitting.

---

## 5. Canonical & Ablation Run Directories in `runs/`

Each directory below contains `manifest.json`, `metrics.json`, `test_y_true.npy`, `test_y_pred.npy`, and `test_logits.npy`:

- **Plain 1D CNN (`legacy_cnn`, Seeds 1–3):**
  - `runs/20260917-185511_legacy_cnn_abl-minmax_only_47a282`
  - `runs/20260917-190328_legacy_cnn_abl-minmax_only_aa9ec9`
  - `runs/20260917-191804_legacy_cnn_abl-minmax_only_db4662`
- **Plain 1D CNN + Shortcuts (`legacy_cnn_shortcuts`, Seeds 1–3):**
  - `runs/20261125-115151_legacy_cnn_shortcuts_abl-minmax_only_56d951`
  - `runs/20261125-121812_legacy_cnn_shortcuts_abl-minmax_only_b41b1f`
  - `runs/20261125-123827_legacy_cnn_shortcuts_abl-minmax_only_130ce3`
- **Plain 1D CNN Strided (`legacy_cnn_strided`, Seeds 1–3):**
  - `runs/20261127-160426_legacy_cnn_strided_abl32-minmax_only_1a4495`
  - `runs/20261127-160846_legacy_cnn_strided_abl32-minmax_only_fc43c8`
  - `runs/20261127-161259_legacy_cnn_strided_abl32-minmax_only_fee048`
- **Plain 1D CNN All-Conv (`legacy_cnn_allconv`, Seeds 1–3):**
  - `runs/20261127-161730_legacy_cnn_allconv_abl32-minmax_only_c57387`
  - `runs/20261127-162235_legacy_cnn_allconv_abl32-minmax_only_3f5040`
  - `runs/20261127-162919_legacy_cnn_allconv_abl32-minmax_only_326a8d`
- **1D ResNet (`resnet`, Seeds 1–3):**
  - `runs/20260917-203405_resnet_abl-minmax_only_953f69`
  - `runs/20260917-204354_resnet_abl-minmax_only_19c8c4`
  - `runs/20260917-210946_resnet_abl-minmax_only_f97c3f`
- **1D ResNet Without Shortcuts (`resnet_no_shortcuts`, Seeds 1–3):**
  - `runs/20261125-131452_resnet_no_shortcuts_abl-minmax_only_2719b8`
  - `runs/20261125-145008_resnet_no_shortcuts_abl-minmax_only_18a0ec`
  - `runs/20261125-155305_resnet_no_shortcuts_abl-minmax_only_860dda`
- **1D ResNet + AvgPool (`resnet_avgpool`, Seeds 1–3):**
  - `runs/20261127-152121_resnet_avgpool_abl32-minmax_only_cd3f7e`
  - `runs/20261127-152932_resnet_avgpool_abl32-minmax_only_b5bc66`
  - `runs/20261127-154032_resnet_avgpool_abl32-minmax_only_ac6d64`
