"""Figures for the 3.2 ablation report. Run after analyse.py and noise.py.
Usage (repo root):  venv/Scripts/python.exe Amos/ablation_3_2/figures.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

D = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(f'{D}/results.json'))
noise = json.load(open(f'{D}/noise.json'))
INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
C = ['#2a78d6', '#eb6834', '#1baf7a']  # validated categorical slots 1-3; parent always slot 1
MK = ['o', 's', '^']
FAMILIES = [('1D ResNet family', [('resnet', 'ResNet (paper)'), ('resnet_avgpool', '+ avg-pool downsampling')]),
            ('Plain CNN family', [('plain', 'Plain CNN (paper)'), ('plain_strided', '(a) stride-3 convs'),
                                  ('plain_allconv', '(b) learned stride-3 conv')])]
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'axes.spines.top': False, 'axes.spines.right': False})

# Fig 1: test accuracy per seed (dots) and mean (bar), one panel per family
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for ax, (title, arms) in zip(axes, FAMILIES):
    for i, (arm, label) in enumerate(arms):
        accs = [r['acc'] for r in res['runs'].values() if r['arm'] == arm]
        m = sum(accs) / len(accs)
        ax.bar(i, m, width=0.55, color=C[i], alpha=0.35, edgecolor=C[i], linewidth=1.5)
        ax.scatter([i] * len(accs), accs, color=C[i], marker=MK[i], s=36, zorder=3,
                   edgecolor=SURF, linewidth=1)
        ax.text(i, max(accs + [m]) + 0.6, f'{m:.1f}', ha='center', color=INK, fontsize=9)
    ax.set_xticks(range(len(arms)), [l for _, l in arms], rotation=12, ha='right')
    ax.set_title(title, color=INK, fontsize=10, loc='left')
    ax.set_ylim(74, 88)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel('30-isolate test accuracy (%)')
fig.tight_layout()
fig.savefig(f'{D}/fig_ablation_accuracy.png', dpi=200)

# Fig 2: accuracy vs added noise sigma, mean +- s.d. over 3 seeds
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
sig = noise['sigmas']
for ax, (title, arms) in zip(axes, FAMILIES):
    for i, (arm, label) in enumerate(arms):
        s = noise['summary'][arm]
        m = [s[str(x)][0] for x in sig]
        sd = [s[str(x)][1] for x in sig]
        ax.fill_between(sig, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)],
                        color=C[i], alpha=0.15, linewidth=0)
        ax.plot(sig, m, color=C[i], marker=MK[i], markersize=5, linewidth=2, label=label)
        ax.annotate(f'{m[-1]:.1f}', (sig[-1], m[-1]), xytext=(5, 0), textcoords='offset points',
                    va='center', color=INK, fontsize=8)
    ax.set_title(title, color=INK, fontsize=10, loc='left')
    ax.set_xlabel('added Gaussian noise $\\sigma$ (normalised units)')
    ax.set_xlim(-0.003, 0.115)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
axes[0].set_ylabel('test accuracy (%)')
fig.tight_layout()
fig.savefig(f'{D}/fig_ablation_noise.png', dpi=200)
print('saved')
