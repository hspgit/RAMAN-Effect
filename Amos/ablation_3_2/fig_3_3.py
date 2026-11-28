"""Feedback 3.3 figure: logged (train-mode) vs clean (eval-mode) losses, per seed.
Usage (repo root):  venv/Scripts/python.exe Amos/ablation_3_2/fig_3_3.py   (after analyse.py)
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(D))
R = json.load(open(f'{D}/results.json'))['runs']
INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
COL = {'plain': '#2a78d6', 'resnet': '#eb6834'}
NAME = {'plain': 'Plain CNN', 'resnet': '1D ResNet'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'axes.spines.top': False, 'axes.spines.right': False})

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={'width_ratios': [1.5, 1]})
for r in R.values():
    if r['arm'] not in COL:
        continue
    h = [x for x in json.load(open(f"{ROOT}/runs/{r['run_id']}/metrics.json"))['history'] if x['phase'] == 'pretrain']
    ep = [x['epoch'] for x in h]
    c = COL[r['arm']]
    a.plot(ep, [x['train_loss'] for x in h], color=c, linewidth=1.5, alpha=0.9)
    a.plot(ep, [x['val_loss'] for x in h], color=c, linewidth=1.5, linestyle='--', alpha=0.9)
    a.scatter([r['best_epoch']], [r['best_val_loss']], color=c, s=22, zorder=3, edgecolor=SURF)
    if ep[-1] < 100:
        a.annotate(f"s{r['seed']} stop", (ep[-1], h[-1]['val_loss']), xytext=(3, 4),
                   textcoords='offset points', fontsize=7, color=MUTED)
a.plot([], [], color=MUTED, label='train loss, train mode (dropout + augmentation)')
a.plot([], [], color=MUTED, linestyle='--', label='validation loss, eval mode')
for k in COL:
    a.plot([], [], color=COL[k], linewidth=4, label=NAME[k])
a.set_ylim(0.15, 1.0)
a.set_xlabel('pre-training epoch')
a.set_ylabel('cross-entropy')
a.set_title('(a) Logged curves, every seed (as in Fig. 9, unaveraged)', loc='left', fontsize=9, color=INK)
a.legend(frameon=False, fontsize=7, loc='upper right')
a.yaxis.grid(True, color=GRID, linewidth=0.8)

# (b) best checkpoint re-evaluated in eval mode on its own train / val split
x = 0
ticks = []
for arm in COL:
    for r in sorted((r for r in R.values() if r['arm'] == arm), key=lambda r: r['seed']):
        b.bar(x - 0.2, r['clean_train_loss'], 0.38, color=COL[arm], alpha=0.45, edgecolor=COL[arm])
        b.bar(x + 0.2, r['clean_val_loss'], 0.38, color=COL[arm], edgecolor=COL[arm])
        b.text(x, max(r['clean_train_loss'], r['clean_val_loss']) + 0.008,
               f"+{r['clean_val_loss'] - r['clean_train_loss']:.3f}", ha='center', fontsize=7, color=INK)
        ticks.append((x, f"{'CNN' if arm == 'plain' else 'Res'}\ns{r['seed']}"))
        x += 1.1
    x += 0.5
b.set_xticks(*zip(*ticks))
b.set_ylabel('cross-entropy (eval mode)')
b.set_ylim(0, 0.45)
b.set_title('(b) Best ckpt, eval mode: train (light) vs val (dark)', loc='left', fontsize=9, color=INK)
b.yaxis.grid(True, color=GRID, linewidth=0.8)
b.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f'{D}/fig_3_3_losses.png', dpi=200)
print('saved')
