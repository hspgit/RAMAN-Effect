# Feedback §3.2: downsampling ablations (runs 3 and 4)

**Compiled:** 2026-11-27 · **Branch:** `amosj` (uncommitted) · **Owner:** Amos Jaimes
**Scope:** two of the four single-factor controls the reviewer asked for in §3.2:

- **Run 4:** the 1D ResNet with average-pool downsampling in place of the strided convolutions and the max pooling.
- **Run 3:** the plain CNN with stride-3 convolutions in place of the average pooling.

Runs 1 and 2 (shortcuts removed, shortcuts added) belong to other team members.

Everything for this report is in [`Amos/ablation_3_2/`](ablation_3_2/): scripts, logs, `results.json`, `noise.json`, figures and per-run test logits.

---

## 1. Summary

1. **Average pooling does not explain the gap.** Giving the ResNet average-pool downsampling leaves its accuracy unchanged: **79.50 ± 0.49 %** vs 79.56 ± 1.78 %. The paired Δ is −0.06 pp, 95 % CI [−5.4, +5.3]. The plain CNN's 4.3-point lead over the ResNet survives intact.
2. **Taking average pooling out of the plain CNN costs nothing.** Swapping it for stride-3 convolutions gives:
   - (a) the existing convs made stride-3: **83.79 ± 0.57 %**, Δ −0.10 pp [−2.3, +2.1];
   - (b) a new learned stride-3 conv in place of each pool: **84.21 ± 1.33 %**, Δ +0.32 pp [−3.4, +4.1].

   No per-seed McNemar test shows a consistent direction.
3. **A smaller receptive field costs nothing.** Arm (a) cuts the plain CNN's theoretical receptive field from 971 to 729 points with no change in accuracy, treatment accuracy or macro-F1.
4. **Average pooling does not give noise robustness.** At σ = 0.10 the plain CNN *without* any average pooling (a) is the most robust arm: 67.5 ± 1.6 % vs 61.5 ± 2.0 % for the paper's plain CNN. Adding average pooling to the ResNet changes nothing (55.8 ± 2.3 vs 54.4 ± 2.1).
5. **Consequence for the paper.** Every causal claim that credits the plain CNN's advantage to **average pooling** (abstract, IV-A, IV-C, IV-D, V-B, Conclusion) or to its **971-point receptive field** (IV-A, V-B, Conclusion) is contradicted by these controls. Those claims should be removed or rewritten (§6). The plain-vs-ResNet gap must come from the remaining factors: shortcuts, depth, BN placement, head/dropout, or capacity. Runs 1 and 2 test these.
6. **Reproducibility check passed.** Re-running both canonical baselines (seed 1) with today's code gives **bit-identical predictions** to the September runs: 0 discordant spectra out of 3,000 for each model. The new arms are therefore directly comparable to the paper's numbers.

---

## 2. What was changed (one factor per arm)

| arm | `--model-type` | change vs parent | params | conv layers | feature lengths | theoretical RF |
|---|---|---|---|---|---|---|
| ResNet (paper) | `resnet` | none | 262,510 | 17 + 3 proj. | 500→250→250→125→63→32 | 435 |
| **ResNet + avg-pool** (run 4) | `resnet_avgpool` | every stride-2 conv → stride-1 conv + `AvgPool1d(2,2)`; stem `MaxPool(3,2,1)` → `AvgPool(3,2,1)` | 262,510 | 17 + 3 proj. | same | 464 |
| Plain CNN (paper) | `legacy_cnn` | none | 40,446 | 6 | 333→111→37→12→4 | 971 |
| **(a) Strided-CNN** (run 3a) | `legacy_cnn_strided` | convs 1–5 become k3 **stride 3**, pools removed | 40,446 | 6 | same | 729 |
| **(b) All-CNN** (run 3b) | `legacy_cnn_allconv` | each `AvgPool(3,3)` → learned `Conv k3 s3 → ReLU → BN` | 60,294 | 11 | same | 971 |

Design notes:

- **Run 4 replaces every decimation in the ResNet: stem, main path and shortcuts.**
  - In the main path the pool sits right after `conv1`, where the stride used to act: `conv k3 s1 → AvgPool 2 → BN → ReLU → conv2 → BN`. A stride-2 conv is a stride-1 conv followed by keeping every second sample; here that sampling step becomes averaging.
  - Each projection shortcut becomes `AvgPool 2 → 1×1 conv → BN`, the ResNet-D form.
  - `ceil_mode=True` keeps the original feature lengths (125→63→32).
  - No parameters were added, so this changes only the downsampling, not the capacity.
- **Run 3 follows the two variants of Springenberg et al. 2015, which the paper cites as `springenberg2015striving`:**
  - (a) keeps the parameter count and drops the receptive field;
  - (b) keeps the receptive field and adds 5 learned layers (+49 % parameters).

  Together they separate "fixed vs learned downsampling" from "receptive-field size".
- The RFs are hand-computed and confirmed by gradient support in `tests/test_ablation_models.py`. One caveat on the 971 figure: on a 1,000-point input the plain CNN's centre unit actually sees only 878 points, because the edges clip it. The 971 in Table II is the unclipped theoretical value.

Code touched:

- [src/model.py](../src/model.py): new `avgpool_down` flag on `ResidualBlock1D` / `Raman1DCNN`.
- [legacy_baseline/model.py](../legacy_baseline/model.py): new `downsample` argument on `LegacyCNN`.
- [main.py](../main.py): three new `--model-type` choices.
- [tests/test_ablation_models.py](../tests/test_ablation_models.py): self-check of shapes, parameter counts and RFs, and confirms the paper's checkpoints still load.

Defaults are unchanged, so every existing checkpoint and command behaves as before.

## 3. Protocol

The protocol is identical to the paper's canonical runs (the `runs/*_abl-minmax_only_*` manifests):

```
python main.py --model-type <arm> --seed {1,2,3} --epochs 100 --finetune-epochs 20 \
               --val-split 0.33 --augment --device cuda --pipeline minmax_only
```

- **Pre-training:** Adam 1e-3, coupled L2 0.01, cosine T_max = 100, patience 10 on validation loss, best weights restored, shift/noise/scale augmentation.
- **Fine-tuning:** Adam 1e-4 for 20 epochs, no augmentation.
- **Test:** one pass on the 3,000-spectrum test set.
- **Hardware:** the same RTX 3060.
- **Wall time:** 4–24 min per run (ResNet-avgpool 8.5 / 11 / 24 min; strided ≈ 4.3 min; all-conv 5–7 min).
- **Comparisons:**
  - Paired on seed against the paper's canonical baseline runs.
  - McNemar per seed, with Edwards correction, on the same 3,000 spectra.
  - Paired t-interval over the 3 seeds (df = 2).

## 4. Results

![accuracy](ablation_3_2/fig_ablation_accuracy.png)

### 4.1 Test-set metrics (mean ± s.d., 3 seeds)

| arm | 30-isolate acc | macro-F1 | treatment acc | MRSA/MSSA acc† | MRSA AUC‡ |
|---|---|---|---|---|---|
| ResNet (paper) | 79.56 ± 1.78 | 79.24 ± 1.83 | 93.86 ± 1.03 | 79.3 ± 3.7 | 0.933 ± 0.024 |
| **ResNet + avg-pool** | **79.50 ± 0.49** | 79.35 ± 0.57 | 94.23 ± 0.38 | 79.7 ± 0.8 | 0.946 ± 0.006 |
| Plain CNN (paper) | 83.89 ± 0.33 | 83.37 ± 0.31 | 96.78 ± 0.13 | 84.2 ± 1.6 | 0.969 ± 0.005 |
| **(a) stride-3 convs** | **83.79 ± 0.57** | 83.48 ± 0.76 | 96.98 ± 0.22 | 83.0 ± 1.9 | 0.949 ± 0.006 |
| **(b) learned stride-3 conv** | **84.21 ± 1.33** | 83.81 ± 1.40 | 97.10 ± 0.20 | 84.7 ± 1.1 | 0.967 ± 0.003 |

- † Same definition as the paper: a spectrum counts as "MRSA" if the 30-way argmax is MRSA 1 or 2, over the 500 *S. aureus* test spectra. This reproduces the paper's 84.2 ± 1.6 / 79.3 ± 3.7 exactly.
- ‡ Per-seed ROC-AUC of the conditional score P(MRSA) / P(MRSA ∪ MSSA), then mean ± s.d. **These are not the paper's 0.983 / 0.971.** See the §3.4 report.

The paper's rows reproduce its Table IV for accuracy, macro-F1 and treatment accuracy to the second decimal.

### 4.2 Paired comparison with the parent (per seed)

| comparison | seed | Δ acc (pp) | b (variant only) | c (parent only) | χ² | p |
|---|---|---|---|---|---|---|
| ResNet+avg-pool vs ResNet | 1 | +2.07 | 226 | 164 | 9.54 | 2.0e-3 |
| | 2 | 0.00 | 195 | 195 | 0.00 | 0.96 |
| | 3 | −2.23 | 158 | 225 | 11.37 | 7.5e-4 |
| | **mean** | **−0.06** | 95 % CI [−5.40, +5.29], p = 0.97 | | | |
| (a) strided vs plain | 1 | +0.60 | 161 | 143 | 0.95 | 0.33 |
| | 2 | −1.10 | 131 | 164 | 3.47 | 0.06 |
| | 3 | +0.20 | 166 | 160 | 0.08 | 0.78 |
| | **mean** | **−0.10** | 95 % CI [−2.31, +2.11], p = 0.86 | | | |
| (b) all-conv vs plain | 1 | +0.43 | 155 | 142 | 0.48 | 0.49 |
| | 2 | −1.23 | 121 | 158 | 4.65 | 0.03 |
| | 3 | +1.77 | 173 | 120 | 9.23 | 2.4e-3 |
| | **mean** | **+0.32** | 95 % CI [−3.41, +4.06], p = 0.75 | | | |

Where a single seed is significant, the next seed flips sign. That is seed-to-seed training variance, not an effect of the change. For contrast, the paper's plain-vs-ResNet comparison wins on all three seeds (p ≤ 4.7e-4). Here the ResNet-avg-pool arm still trails the plain CNN by 4.4 pp on every seed (79.5 vs 83.9).

### 4.3 Noise robustness (the IV-D claim)

![noise](ablation_3_2/fig_ablation_noise.png)

Gaussian noise is added to the normalised test spectra, where the σ = 0.01 training augmentation acts. Each σ uses one fixed draw (seed 0) shared by all models. The table gives test accuracy (%), mean ± s.d. over 3 training seeds:

| σ | 0 | 0.01 | 0.02 | 0.03 | 0.05 | 0.07 | 0.10 |
|---|---|---|---|---|---|---|---|
| ResNet (paper) | 79.6 ± 1.8 | 79.3 ± 1.8 | 79.0 ± 1.6 | 77.9 ± 1.7 | 75.2 ± 1.7 | 69.3 ± 2.1 | 54.4 ± 2.1 |
| ResNet + avg-pool | 79.5 ± 0.5 | 79.2 ± 0.4 | 79.3 ± 0.6 | 77.9 ± 0.9 | 75.4 ± 0.7 | 69.3 ± 1.5 | 55.8 ± 2.3 |
| Plain CNN (paper) | 83.9 ± 0.3 | 83.7 ± 0.4 | 83.2 ± 0.4 | 82.7 ± 0.8 | 80.4 ± 0.6 | 75.5 ± 0.5 | 61.5 ± 2.0 |
| (a) stride-3 convs | 83.8 ± 0.6 | 83.7 ± 0.4 | 83.5 ± 0.7 | 82.4 ± 0.3 | 80.7 ± 0.7 | 76.0 ± 0.9 | **67.5 ± 1.6** |
| (b) learned stride-3 conv | 84.2 ± 1.4 | 84.0 ± 1.3 | 83.9 ± 1.6 | 82.6 ± 1.5 | 80.8 ± 1.8 | 75.2 ± 1.4 | 62.9 ± 1.8 |

- In the paper's mapping, σ = 0.05 is SNR ≈ 2.1 and σ = 0.10 is SNR ≈ 1.1.
- The ResNet curves overlap at every σ.
- In the plain family, the arm with *no* average pooling (a) degrades least.

The noise gap between the families (≈ 5–7 pp) is the same gap as at σ = 0. So the plain CNN is not more noise-*tolerant*; it is more accurate at every σ.

These are also the three-seed, ± s.d. numbers that feedback §3.7 asks for in Fig. 8a. The paper's single-seed values differ slightly: it reports 79.0 / 63.3 (plain) and 75.9 / 58.7 (ResNet) at σ = 0.05 / 0.10.

### 4.4 Training dynamics

| arm | stopped epoch (s1/s2/s3) | best val loss | clean train loss* | clean train acc* |
|---|---|---|---|---|
| ResNet | 40 / 100 / 100 | 0.307 ± 0.076 | 0.258 ± 0.100 | 93.4 ± 3.5 |
| ResNet + avg-pool | 29 / 45 / 100 | 0.375 ± 0.103 | 0.340 ± 0.129 | 90.0 ± 4.8 |
| Plain CNN | 56 / 100 / 100 | 0.254 ± 0.035 | 0.221 ± 0.043 | 94.7 ± 1.5 |
| (a) strided | 30 / 29 / 31 | 0.326 ± 0.008 | 0.311 ± 0.006 | 92.0 ± 0.2 |
| (b) all-conv | 28 / 38 / 34 | 0.284 ± 0.013 | 0.263 ± 0.011 | 93.1 ± 0.1 |

\* Eval mode (no dropout, no augmentation) on the exact 40,200-spectrum pre-training train split, best checkpoint.

- Both stride-3 arms early-stop around epoch 30 with a higher pre-training validation loss than the plain CNN. They still reach the same test accuracy after fine-tuning.
- The pre-training validation loss therefore does not predict test accuracy across these arms. This matters for any loss-curve argument (§3.3).

## 5. Interpretation

- **Average pooling.** Neither adding it to the ResNet nor removing it from the plain CNN moves test accuracy, treatment accuracy or noise robustness beyond seed noise. Fixed average pooling and learned strided downsampling are interchangeable on this dataset and protocol.
- **Receptive field.** Shrinking the plain CNN's RF by 25 % (971 → 729) changes nothing. The ResNet at 464 still loses 4.3 pp to the plain CNN at 729. What these runs do *not* test is a plain CNN at an RF as small as the ResNet's (≈ 450). A plain CNN with RF ≈ 450 would be the cleanest follow-up; it needs one fewer stride-3 stage, so fewer pooling steps.
- **What remains.** The plain-vs-ResNet gap is not a downsampling effect. The live candidates are the shortcuts themselves, depth (17 vs 6), BN placement, head and dropout (FC 128 + dropout 0.4 vs dropout 0.3 + linear), and parameter count. The team's runs 1 and 2 (shortcuts removed / added) address the first. Seed-to-seed variance is large (ResNet s.d. 1.8 pp; single-seed McNemar flips sign), so more seeds would sharpen every conclusion. The runs are cheap: 4–24 min each.

## 6. Changes this forces in the manuscript

| where | current claim | proposed change |
|---|---|---|
| Abstract (l. 84–85) | "average pooling renders the plain CNN more resilient to stochastic point noise" | Delete, or: "Downsampling ablations show that neither average pooling nor the larger receptive field accounts for the plain CNN's advantage." |
| Abstract / Conclusion (l. 87, 1164, 1168–1170) | "compact plain CNNs with multi-scale pooling …", "plain architectures with expansive receptive fields provide a more robust … inductive bias" | Drop "multi-scale pooling" and "expansive receptive fields" as explanations; state the ablation result instead. |
| IV-A (l. 899–902) | tighter diagonal "reflecting the benefit of its broader receptive field (971 vs 435) and average pooling" | "Replacing the plain CNN's average pooling with stride-3 convolutions (RF 729) or learned stride-3 layers, or giving the ResNet average-pool downsampling, changes accuracy by ≤ 0.3 pp (§III-C ablation), so the difference cannot be attributed to pooling or receptive field." |
| IV-C (l. 981–984) | "multi-scale average pooling stages preserve broad envelope differences … without overfitting" | Delete. MRSA/MSSA binary accuracy is the same without average pooling (83.0 ± 1.9 and 84.7 ± 1.1 vs 84.2 ± 1.6). |
| IV-D (l. 1007–1009) | "fixed average pooling … act as effective spatial low-pass filters, mitigating point-wise Gaussian perturbations" | Replace with the §4.3 result: the arm without average pooling is the most robust at σ = 0.10. The plain CNN's margin under noise equals its margin at σ = 0. Add ± s.d. to Fig. 8a (also feedback §3.7). |
| V-B (l. 1107–1124) | whole subsection argues RF + low-pass pooling | Rewrite as a negative result. Keep the cross-band (1003 / 1650 cm⁻¹) idea only as an untested hypothesis, noting that RF ≥ 729 is not needed. |
| III-C list (l. 588–596) | RF and downsampling listed as confounds | Add: "Two single-factor controls (Table X) rule out downsampling and receptive field (≥ 729 points) as causes." |
| Table II | RF 971 / 435 | Optionally footnote that the plain CNN's centre unit sees 878 in-input points (971 unclipped). |

A new table with the §4.1 / §4.2 numbers can go into III-C or an appendix. The figures above are ready to use.

## 7. Caveats

- **Three seeds, df = 2.** The CIs are wide (±2–5 pp), but they are centred on zero for every arm, while the plain-vs-ResNet effect is ~4.3 pp and consistent on every seed.
- **Reload drift.** Reloaded checkpoints reproduce the saved test predictions to ≥ 99.5 %. The σ = 0 column of the noise table can differ by ≤ 0.04 pp from the single-pass accuracy because cuDNN kernels are not bit-deterministic across processes. All §4.1 discrete metrics come from each run's own saved single test pass.
- **One noise draw.** Noise uses a single fixed draw per σ; the ± in §4.3 covers training seeds only.

## 8. Reproduce

```
bash Amos/ablation_3_2/run_queue.sh              # 9 ablation runs + 2 baseline repro runs (~1.5 h on RTX 3060)
venv/Scripts/python.exe tests/test_ablation_models.py
venv/Scripts/python.exe Amos/ablation_3_2/analyse.py   # -> results.json, logits_*.npy
venv/Scripts/python.exe Amos/ablation_3_2/noise.py     # -> noise.json
venv/Scripts/python.exe Amos/ablation_3_2/figures.py   # -> fig_ablation_*.png
```

Run directories (in `runs/`):

| arm | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| ResNet + avg-pool | `20261127-152121_…_cd3f7e` | `20261127-152932_…_b5bc66` | `20261127-154032_…_ac6d64` |
| (a) strided | `20261127-160426_…_1a4495` | `20261127-160846_…_fc43c8` | `20261127-161259_…_fee048` |
| (b) all-conv | `20261127-161730_…_c57387` | `20261127-162235_…_3f5040` | `20261127-162919_…_326a8d` |
| repro (plain / ResNet, s1) | `20261127-163522_legacy_cnn_repro…_fdab8a` | `20261127-164336_resnet_repro…_f94608` | |
