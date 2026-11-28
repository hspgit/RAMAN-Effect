# Feedback §3.3 (Fig. 9 vs Discussion) and §3.4 (MRSA comparison)

**Compiled:** 2026-11-27 · **Branch:** `amosj` (uncommitted) · **Owner:** Amos Jaimes
**Depends on:** [ABLATION_3_2_REPORT.md](ABLATION_3_2_REPORT.md), which covers runs 3 and 4 and the reproducibility check.

The numbers below come from the paper's canonical checkpoints (`runs/*_abl-minmax_only_*`) and the §3.2 ablation runs. They were recomputed by the committed scripts in [`Amos/ablation_3_2/`](ablation_3_2/):

- `analyse.py` → `results.json`
- `mrsa.py` → `mrsa.json`
- `fig_3_3.py`

Nothing in `paper/overleaf/main.tex` was edited. Every proposed change is ready-to-paste LaTeX below, with the line numbers of the current repo copy.

---

## §3.3: Fig. 9 contradicts the Discussion

### Finding

The reviewer is right, and the data go one step further: **the ResNet neither overfits nor underfits. It fits the training data as well as the plain CNN and generalises worse from that fit.**

| per seed | plain s1 | plain s2 | plain s3 | ResNet s1 | ResNet s2 | ResNet s3 |
|---|---|---|---|---|---|---|
| stopped / best epoch | 56 / 46 | 100 / 98 | 100 / 99 | **40 / 30** | 100 / 97 | 100 / 100 |
| Fig. 9 train loss (train mode)\* | 0.346 | 0.265 | 0.268 | 0.508 | 0.304 | 0.306 |
| **clean train loss (eval mode)**† | 0.270 | **0.195** | **0.198** | 0.374 | **0.203** | **0.198** |
| clean val loss | 0.294 | 0.234 | 0.234 | 0.394 | 0.266 | 0.259 |
| val − train gap | 0.024 | 0.039 | 0.036 | 0.021 | **0.063** | **0.061** |
| clean train acc (%) | 93.0 | 95.7 | 95.5 | 89.4 | 95.2 | 95.5 |
| val acc (%) | 91.8 | 94.0 | 93.8 | 88.3 | 92.4 | 92.6 |
| test acc (%) | 83.6 | 84.2 | 83.9 | 78.0 | 79.2 | 81.5 |

\* As logged during pre-training (`metrics.json`) at the best epoch: dropout active, shift/noise/scale augmentation on, averaged over the epoch while the weights move. This is the quantity Fig. 9 plots.
† The best checkpoint (`reference.pth`) re-run in eval mode on its own 40,200-spectrum training split.

![3.3](ablation_3_2/fig_3_3_losses.png)

1. **Fig. 9's training curve is not a measure of fit.** It is logged in training mode, so it sits *above* the validation loss for both networks. That alone shows it cannot be read for overfitting. The training-mode inflation is larger for the ResNet: 0.10 vs 0.07 above its clean loss, consistent with its heavier head regularisation (FC 128 + dropout 0.4).
2. **At matched training length the two fits are identical.** For seeds 2 and 3, both of which ran all 100 epochs, the clean training loss is 0.203 / 0.198 for the ResNet against 0.195 / 0.198 for the plain CNN. Training accuracy is 95.2 / 95.5 vs 95.7 / 95.5.
   - There is no "lower training loss" signature, so no overfitting.
   - The final fit is also not worse, so no underfitting at convergence.
3. **The ResNet generalises worse from the same fit.**
   - Its val − train gap is 0.062 vs 0.037.
   - In-distribution validation accuracy is 1.2–1.6 pp lower.
   - The test gap is larger still: 5.1 / 2.4 pp on seeds 2 / 3 on the independently cultured 2 s set. About half the test gap therefore appears only under the 1 s → 2 s acquisition shift.
4. **The ResNet optimises more slowly and less stably.**
   - At epoch 10 its train-mode loss is 0.61 vs 0.40.
   - Its validation curve has large spikes (panel a).
   - Seed 1 was early-stopped at epoch 40 (best 30) at val loss 0.394, before converging. That is the weakest ResNet result (78.0 %) and the source of most of its ±1.8.
   - The three-seed *mean* curve in Fig. 9 hides this, because it mixes runs of 40 and 100 epochs.
5. **Capacity is not the variable.** From §3.2: adding 49 % parameters to the plain CNN (learned stride-3 layers, 60,294 parameters) leaves accuracy unchanged at 84.2 ± 1.3 %. The ResNet keeps its deficit whether it downsamples by striding or by average pooling (79.5 ± 0.5 %).

**Conclusion for the text:** this is an optimisation / inductive-bias story, not "excess capacity fits instrument noise", and not "constrained capacity is a structural regulariser". The §3.2 runs 1 and 2 (shortcuts removed / added) are what can say whether the shortcuts are the cause.

### Proposed LaTeX: IV-E, replace l. 1049–1051 ("Furthermore, the plain CNN maintains … low-SNR spectral data.")

```latex
The training losses in \cref{fig:curves} are logged in training mode, with dropout
and on-the-fly augmentation active, and therefore lie above the validation loss for
both networks; they measure optimisation progress, not fit. Re-evaluated in evaluation
mode on their own 40{,}200-spectrum training split, the best checkpoints of the two
networks fit the training data equally well once both have run the full 100 epochs
(seeds 2 and 3: clean training loss $0.203$ and $0.198$ for the 1D ResNet, $0.195$
and $0.198$ for the plain CNN), whereas the ResNet's validation loss remains higher
($0.266$ and $0.259$ vs.\ $0.234$). The ResNet thus shows neither the lower training
loss that overfitting would produce nor a worse final fit; it converges more slowly,
with larger validation-loss spikes, and generalises less well from the same fit.
```

Also **replace the Fig. 9 caption (l. 1067–1070)** and preferably the figure itself with `Amos/ablation_3_2/fig_3_3_losses.png` panel (a). Per-seed curves show the early stops that the mean curve hides; the proofread note S2 flagged the same thing.

```latex
  \caption{Pre-training cross-entropy for every seed: training loss as logged in
  training mode (solid; dropout and augmentation active) and validation loss in
  evaluation mode (dashed). Dots mark the restored best epoch; ResNet seed~1 and
  plain-CNN seed~1 stopped early at epochs 40 and 56.}
```

### Proposed LaTeX: V-A, replace the third paragraph (l. 1099–1105, "Furthermore, deep residual stacks … peak relationships.")

```latex
The ResNet's deficit is not explained by excess capacity. Overfitting would appear as
a lower training loss with a higher validation loss; instead, evaluated without dropout
or augmentation, both networks reach the same training loss after 100 epochs
($\approx 0.20$, \cref{sec:res-dynamics}), while the ResNet's validation loss is higher
(validation--training gap $0.062$ vs.\ $0.037$), its validation accuracy is 1.2--1.6
points lower, and its test-set deficit widens to 2.4--5.1 points under the
\sunit{1}$\rightarrow$\sunit{2} acquisition shift. Capacity alone is also ruled out by
the ablations (\cref{sec:models-scope}): giving the plain CNN 49\% more parameters
(learned stride-3 downsampling, 60{,}294 parameters) leaves its accuracy unchanged
($84.2 \pm 1.3\%$), and the ResNet keeps its deficit with average-pool downsampling
($79.5 \pm 0.5\%$). What does differ is optimisation: the ResNet converges more slowly
(training-mode loss $0.61$ vs.\ $0.40$ at epoch~10), its validation loss fluctuates
more, and with patience-10 early stopping one of its three runs halted at epoch~40
before converging, producing its weakest result ($78.0\%$). The evidence therefore
points to optimisation dynamics and inductive bias, not to capacity; whether the
shortcuts themselves are responsible is tested directly by the shortcut ablations.
```

Delete the "information bottleneck" sentence (l. 1104–1105). Nothing measured supports it.

> If runs 1 and 2 (shortcuts removed / added) land, the last sentence should state their result.

---

## §3.4: the MRSA comparison is selective

### Where Ho's numbers come from

Ho et al. 2019, Nat. Commun. 10:4927 (PMC6960993), quoted from the Results section "Identification of empiric treatments and antibiotic resistance" and from Fig. 3:

- **The model.** Ho et al. "train a binary CNN classifier to differentiate between methicillin-resistant and -susceptible isolates of *S. aureus*". This is a dedicated model, pre-trained "on the reference MRSA and MSSA isolates".
- **Accuracy: 89.1 ± 0.1 %.** Given in the Results and the Fig. 3a caption. The abstract rounds it to "89±0.1%".
- **AUC: 0.953.** Results: "The area under the curve (AUC) is 0.953". Fig. 3b caption: "with an AUC of 0.953".
- **What we could not check.** The full text we retrieved does not say what the ± on 89.1 is taken over (the 82.2 and 97.0 are "across 5 train and validation splits"). Someone should check Ho's Methods before citing it. ⚠

### Where *our* 0.983 / 0.971 came from: not reproducible

- **No script.** The repo has no script that computes them. Proofread note B4 says the same.
- **None of the definitions match.** We recomputed the AUC from the canonical checkpoints under more than ten score / population definitions, and none gives the plain CNN 0.983.
- **Closest match: the wrong population.** The ResNet's 0.971 is reproduced exactly by **P(MRSA) scored over all 3,000 test spectra** (MRSA vs everything): 0.971 ± 0.012 per seed. On that population the plain CNN scores 0.987, not 0.983.

  That population is not the "n = 500 *S. aureus* spectra" the Fig. 7 caption states. It is a much easier task: the negatives include 2,500 non-staphylococcal spectra.
- **Recommendation.** Replace both values with the per-seed numbers below. Those are computed by the committed `mrsa.py` on the 500-spectrum population the caption describes.

### Recomputed (500 *S. aureus* test spectra, mean ± s.d. over seeds 1–3)

| model | AUC (conditional score) | acc, conditional | sens / spec, conditional | acc, unconditional | sens / spec, unconditional |
|---|---|---|---|---|---|
| Ho et al. binary CNN [11] | 0.953 | 89.1 ± 0.1 | n/a | n/a | n/a |
| 1D ResNet (ours) | 0.933 ± 0.024 | 84.1 ± 4.2 | 81.2 ± 10.3 / 86.0 ± 0.7 | 79.3 ± 3.7 | 69.5 ± 9.2 / 85.9 ± 0.4 |
| Plain CNN (ours) | **0.969 ± 0.005** | **89.6 ± 1.1** | 88.8 ± 2.1 / 90.1 ± 0.8 | 84.2 ± 1.6 | 75.5 ± 3.5 / 90.0 ± 0.3 |

- **Unconditional** is the paper's current definition: a spectrum is MRSA if the 30-way argmax is MRSA 1 or 2. This reproduces 84.2 / 79.3 exactly. It counts every *S. aureus* spectrum predicted as another species as an error; 5.9 % of them for the plain CNN, 7.3 % for the ResNet.
- **Conditional** uses s = P(MRSA) / (P(MRSA) + P(MSSA)), the model's MRSA probability given that the spectrum is *S. aureus*. Accuracy is s at a 0.5 threshold, and the AUC is computed from s.
- Per-seed AUCs: plain 0.963 / 0.974 / 0.970; ResNet 0.908 / 0.955 / 0.936.
- The two ablation arms are in `mrsa.json`.

![roc](ablation_3_2/fig_roc_mrsa_seeds.png)

**Honest reading.**

- **Unconditional.** Against Ho's dedicated binary classifier, our 30-way plain CNN **loses 4.9 pp** (84.2 vs 89.1).
- **Conditional.** It is **comparable**: 89.6 ± 1.1 % accuracy and AUC 0.969 ± 0.005 vs 0.953. But that read-out assumes the species is already known to be *S. aureus*, so it is still not the same task as a purpose-built binary model.
- **ResNet.** The 1D ResNet is below Ho on every metric.

### Proposed LaTeX: Table IV (l. 843–853)

Replace the last column with two columns, and change the Ho row.

```latex
  \begin{tabular}{@{}l c c c c c@{}}
    \toprule
    Model & 30-isolate Acc.\ (\%) & Macro-F1 (\%) & Treatment Acc.\ (\%) & MRSA/MSSA Acc.\ (\%)\tnote{b} & MRSA/MSSA AUC\tnote{b} \\
    \midrule
    LR \cite{ho2019rapid}                  & 75.7            & --              & 93.3            & --  & -- \\
    SVM \cite{ho2019rapid}                 & 74.9            & --              & 92.2            & --  & -- \\
    ResNet-25$^\dagger$ \cite{ho2019rapid} & 82.2\,$\pm$\,0.3 & --              & 97.0\,$\pm$\,0.3 & 89.1\,$\pm$\,0.1\tnote{a} & 0.953\tnote{a} \\
    \midrule
    1D ResNet (ours)                       & 79.6\,$\pm$\,1.8 & 79.2\,$\pm$\,1.8 & 93.9\,$\pm$\,1.0 & 84.1\,$\pm$\,4.2 & 0.933\,$\pm$\,0.024 \\
    Plain CNN (ours)                       & \textbf{83.9\,$\pm$\,0.3} & \textbf{83.4\,$\pm$\,0.3} & \textbf{96.8\,$\pm$\,0.1} & \textbf{89.6\,$\pm$\,1.1} & \textbf{0.969\,$\pm$\,0.005} \\
    \bottomrule
  \end{tabular}
  \begin{tablenotes}\footnotesize
    \item[a] Dedicated binary CNN trained on the MRSA and MSSA reference isolates
             (\cite{ho2019rapid}, Results and Fig.~3); not the 30-class ResNet-25.
    \item[b] Ours: 30-way models read out on the 500 \textit{S.~aureus} test spectra with the
             conditional score $P(\text{MRSA})/(P(\text{MRSA})+P(\text{MSSA}))$; accuracy at
             threshold 0.5. Mean $\pm$ s.d.\ over seeds 1--3.
  \end{tablenotes}
```

Table IV becomes a `threeparttable`, so wrap it the way Table I is wrapped. The bold on the plain CNN's MRSA accuracy is debatable, since it beats Ho by only 0.5 pp under a looser task. Consider un-bolding it.

### Proposed LaTeX: IV-C, replace l. 969–984 ("\Cref{fig:roc} displays … high-frequency measurement noise.")

```latex
We did not train a dedicated binary classifier; instead, the 30-way models are read
out on the 500 \textit{S.~aureus} test spectra in two ways. The \emph{unconditional}
read-out calls a spectrum MRSA when the 30-way prediction is MRSA~1 or~2, and so also
counts \textit{S.~aureus} spectra assigned to another species as errors. The
\emph{conditional} read-out uses the score
$s = P(\text{MRSA})/(P(\text{MRSA})+P(\text{MSSA}))$, the model's MRSA probability given
that the spectrum is \textit{S.~aureus}, thresholded at 0.5; it presumes the species is
known and is the closest analogue to a binary classifier. \Cref{fig:roc} shows the ROC
curves of $s$ for every seed. The plain CNN reaches a ROC-AUC of $0.969 \pm 0.005$
(seeds 1--3: 0.963, 0.974, 0.970) and the 1D ResNet $0.933 \pm 0.024$. Conditional
accuracy is $89.6 \pm 1.1\%$ for the plain CNN (sensitivity $88.8 \pm 2.1\%$,
specificity $90.1 \pm 0.8\%$) and $84.1 \pm 4.2\%$ for the ResNet; unconditional
accuracy is $84.2 \pm 1.6\%$ and $79.3 \pm 3.7\%$.

Ho~\textit{et al.}\ trained a binary CNN specifically for this task on the MRSA and
MSSA reference isolates and report $89.1 \pm 0.1\%$ accuracy and an AUC of 0.953
\cite{ho2019rapid}. Our 30-way plain CNN is 4.9 points less accurate under the
unconditional read-out, and comparable under the conditional one
($89.6 \pm 1.1\%$, AUC $0.969 \pm 0.005$). The comparison is not like-for-like: the
conditional read-out assumes the species is already known, Ho's model is purpose-built
for the binary task, and the two $\pm$ are computed over different sources of
variation (our three training seeds). The 1D ResNet is below Ho's binary classifier
under both read-outs.
```

Delete the PBP2a / peptidoglycan mechanism sentence and the "multi-scale average pooling … without overfitting" sentence (l. 978–984):

- The mechanism is not tested here (proofread S7).
- The pooling claim is contradicted by §3.2: the plain CNN without average pooling has the same MRSA accuracy.

**Fig. 7:** replace `figures/fig_roc_mrsa.pdf` with `Amos/ablation_3_2/fig_roc_mrsa_seeds.png`, exported to PDF if needed, and use this caption:

```latex
  \caption{ROC curves of the conditional MRSA score
  $P(\text{MRSA})/(P(\text{MRSA})+P(\text{MSSA}))$ on the 500 \textit{S.~aureus} test
  spectra (200 MRSA, 300 MSSA), one curve per seed; legend gives mean $\pm$ s.d.\ AUC.
  The dotted diagonal denotes chance.}
```

### Proposed LaTeX: Abstract, replace l. 81–84 ("For binary MRSA … for the ResNet.")

```latex
For MRSA versus MSSA discrimination read out from the 30-way models, the plain CNN
reaches a ROC-AUC of $0.969 \pm 0.005$ and $89.6 \pm 1.1\%$ accuracy given the species
($0.933 \pm 0.024$ and $84.1 \pm 4.2\%$ for the ResNet), comparable to the $89.1\%$ of
a dedicated binary classifier on the same data.
```

---

## Open items for the team

1. **Ho's ± on 89.1.** Check in Ho's Methods what the ± is computed over before the "different sources of variation" sentence goes in.
2. **Where 0.983 came from.** Ask whoever produced Fig. 7 / Table IV. If it was the MRSA-vs-all-3,000 population, the old caption ("n = 500") was wrong as well as unreproducible.
3. **Runs 1 and 2 (shortcut ablations).** Their result should finish the V-A paragraph.
4. **Unchanged references.** Section V-B, the Conclusion and the abstract still cite average pooling and receptive field as causes. The 3.2 report §6 lists those replacements.
