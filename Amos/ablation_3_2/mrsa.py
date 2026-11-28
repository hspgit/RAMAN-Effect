"""Feedback 3.4: MRSA vs MSSA metrics per seed, every arm, plus a per-seed ROC figure.
Usage (repo root):  venv/Scripts/python.exe Amos/ablation_3_2/mrsa.py   (after analyse.py saved logits)

Population: the 500 S. aureus test spectra (MRSA 1-2 = isolates 16, 17; MSSA 1-3 = 14, 15, 18).
Read-outs from the 30-way model:
  unconditional  MRSA if the 30-way argmax is isolate 16 or 17 (the paper's 84.2 / 79.3 definition)
  conditional    s = P(MRSA) / (P(MRSA) + P(MSSA)), i.e. MRSA probability given S. aureus;
                 accuracy at s > 0.5, ROC-AUC from s
  auc_all3000    P(MRSA) scored over all 3,000 test spectra (MRSA vs everything): reproduces the
                 paper's ResNet 0.971, so it is the likely origin of Table IV's AUC column.
Writes mrsa.json and fig_roc_mrsa_seeds.png.
"""
import json
import os
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(D))
MRSA, MSSA = [16, 17], [14, 15, 18]
ARMS = ['plain', 'resnet', 'plain_strided', 'plain_allconv', 'resnet_avgpool']


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    runs = json.load(open(f'{D}/results.json'))['runs']
    y = np.load(f'{ROOT}/data/y_test.npy').astype(int)
    sa = np.isin(y, MRSA + MSSA)
    pos = np.isin(y[sa], MRSA)
    out, curves = {}, {}
    for arm in ARMS:
        rows = []
        for r in sorted((r for r in runs.values() if r['arm'] == arm), key=lambda r: r['seed']):
            p = softmax(np.load(f"{D}/logits_{r['run_id']}.npy"))
            pred = np.load(f"{ROOT}/runs/{r['run_id']}/test_y_pred.npy")[sa]
            s = p[sa][:, MRSA].sum(1) / p[sa][:, MRSA + MSSA].sum(1)
            cond, unc = s > 0.5, np.isin(pred, MRSA)
            rows.append({
                'seed': r['seed'], 'auc': roc_auc_score(pos, s),
                'acc_cond': (cond == pos).mean() * 100, 'sens_cond': cond[pos].mean() * 100,
                'spec_cond': (~cond[~pos]).mean() * 100,
                'acc_uncond': (unc == pos).mean() * 100, 'sens_uncond': unc[pos].mean() * 100,
                'spec_uncond': (~unc[~pos]).mean() * 100,
                'pct_sa_predicted_as_sa': np.isin(pred, MRSA + MSSA).mean() * 100,
                'auc_all3000': roc_auc_score(np.isin(y, MRSA), p[:, MRSA].sum(1)),
            })
            curves.setdefault(arm, []).append(roc_curve(pos, s)[:2])
        out[arm] = {'per_seed': rows,
                    'mean_sd': {k: [st.mean(x[k] for x in rows), st.stdev(x[k] for x in rows)]
                                for k in rows[0] if k != 'seed'}}
        print(f'{arm:15s}', '  '.join(f'{k} {m:.3f}±{s:.3f}' for k, (m, s) in out[arm]['mean_sd'].items()))
    json.dump(out, open(f'{D}/mrsa.json', 'w'), indent=1)

    INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
    col = {'plain': '#2a78d6', 'resnet': '#eb6834'}
    name = {'plain': 'Plain CNN', 'resnet': '1D ResNet'}
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                         'figure.facecolor': SURF, 'axes.facecolor': SURF,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle=':', linewidth=1)
    for arm in col:
        m, s = out[arm]['mean_sd']['auc']
        for i, (fpr, tpr) in enumerate(curves[arm]):
            ax.plot(fpr, tpr, color=col[arm], linewidth=1.5, alpha=0.85,
                    label=f'{name[arm]}  AUC {m:.3f} ± {s:.3f}' if i == 0 else None)
    ax.set_xlabel('false-positive rate (MSSA called MRSA)')
    ax.set_ylabel('true-positive rate (MRSA called MRSA)')
    ax.set_title('MRSA vs MSSA, n = 500, one curve per seed', loc='left', fontsize=9, color=INK)
    ax.legend(frameon=False, loc='lower right', fontsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(f'{D}/fig_roc_mrsa_seeds.png', dpi=200)


if __name__ == '__main__':
    main()
