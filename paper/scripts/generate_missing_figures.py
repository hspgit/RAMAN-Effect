import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.environ['MPLCONFIGDIR'] = '/tmp/mpl_config'

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def load_canonical_runs(repo_root, model_type):
    out = {}
    for d in sorted(glob.glob(os.path.join(repo_root, f'runs/*_{model_type}_abl*minmax_only_*'))):
        man = json.load(open(os.path.join(d, 'manifest.json')))
        if man['args']['model_type'] != model_type:
            continue
        met = json.load(open(os.path.join(d, 'metrics.json')))
        seed = man['args']['seed']
        yt = np.load(os.path.join(d, 'test_y_true.npy'))
        yp = np.load(os.path.join(d, 'test_y_pred.npy'))
        lg_path = os.path.join(d, 'test_logits.npy')
        lg = np.load(lg_path) if os.path.exists(lg_path) else None
        out[seed] = {'dir': d, 'man': man, 'met': met, 'yt': yt, 'yp': yp, 'logits': lg}
    return out


# Pre-computed 3-seed noise evaluation (mean, sd across seeds 1--3 on minmax_only test spectra,
# Gaussian noise with RNG seed 0 at sigma in [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10]).
NOISE_3SEED = {
    'sigmas': [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10],
    'snr_estimates': [4.1, 3.8, 3.3, 2.8, 2.1, 1.6, 1.1],
    'legacy_cnn': {
        'mean': [83.89, 83.72, 83.21, 82.68, 80.42, 75.46, 61.47],
        'sd':   [0.33,  0.39,  0.38,  0.76,  0.63,  0.51,  2.02],
    },
    'legacy_cnn_strided': {
        'mean': [83.79, 83.66, 83.48, 82.41, 80.66, 76.04, 67.47],
        'sd':   [0.57,  0.44,  0.70,  0.34,  0.66,  0.86,  1.55],
    },
    'resnet': {
        'mean': [79.56, 79.32, 78.96, 77.86, 75.16, 69.32, 54.41],
        'sd':   [1.78,  1.82,  1.64,  1.72,  1.71,  2.06,  2.11],
    },
    'resnet_avgpool': {
        'mean': [79.50, 79.20, 79.27, 77.87, 75.37, 69.30, 55.79],
        'sd':   [0.49,  0.45,  0.58,  0.93,  0.74,  1.47,  2.34],
    },
}


def generate_all_figures():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    output_dir = os.path.join(repo_root, 'paper', 'overleaf', 'figures')
    os.makedirs(output_dir, exist_ok=True)

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
        'font.size': 8,
        'axes.labelsize': 8.5,
        'axes.titlesize': 9,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'legend.fontsize': 7.0,
        'figure.titlesize': 9.5,
        'lines.linewidth': 1.5,
        'lines.markersize': 4.5,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'pdf.fonttype': 42,
    })

    cnn_runs = load_canonical_runs(repo_root, 'legacy_cnn')
    res_runs = load_canonical_runs(repo_root, 'resnet')

    # -----------------------------------------------------------------
    # FIGURE 1: fig_roc_mrsa.pdf (3-Seed Conditional ROC Curves)
    # -----------------------------------------------------------------
    print("Generating Figure 1: fig_roc_mrsa.pdf (3 seeds)...")
    mssa_ids = [14, 15, 18]
    mrsa_ids = [16, 17]

    fig, ax = plt.subplots(figsize=(3.5, 3.2), dpi=300)
    fpr_grid = np.linspace(0.0, 1.0, 201)

    for label, runs_dict, color, ls in [
        ('Plain 1D CNN', cnn_runs, '#1f77b4', '-'),
        ('1D ResNet', res_runs, '#d62728', '--'),
    ]:
        tprs = []
        aucs = []
        for s, g in sorted(runs_dict.items()):
            yt = g['yt']
            sa_mask = np.isin(yt, mssa_ids + mrsa_ids)
            y_bin = np.isin(yt[sa_mask], mrsa_ids).astype(int)
            probs = softmax(g['logits'])[sa_mask]
            score = probs[:, mrsa_ids].sum(axis=1) / probs[:, mrsa_ids + mssa_ids].sum(axis=1)
            fpr, tpr, _ = roc_curve(y_bin, score)
            aucs.append(roc_auc_score(y_bin, score))
            ax.plot(fpr, tpr, color=color, linestyle=ls, lw=0.8, alpha=0.35)
            tprs.append(np.interp(fpr_grid, fpr, tpr))
            tprs[-1][0] = 0.0

        mean_tpr = np.mean(tprs, axis=0)
        sd_tpr = np.std(tprs, axis=0, ddof=1)
        mean_auc = float(np.mean(aucs))
        sd_auc = float(np.std(aucs, ddof=1))

        ax.plot(fpr_grid, mean_tpr, color=color, linestyle=ls, lw=1.8,
                label=f'{label} (AUC = {mean_auc:.3f} \u00b1 {sd_auc:.3f})')
        ax.fill_between(fpr_grid,
                        np.clip(mean_tpr - sd_tpr, 0, 1),
                        np.clip(mean_tpr + sd_tpr, 0, 1),
                        color=color, alpha=0.14)

    ax.plot([0, 1], [0, 1], color='#7f7f7f', linestyle=':', lw=1.1, label='Chance (AUC = 0.500)')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('False Positive Rate (1 \u2212 Specificity)')
    ax.set_ylabel('True Positive Rate (Sensitivity)')
    ax.set_title('MRSA vs. MSSA Discrimination (3 Seeds)', fontweight='bold')
    ax.legend(loc='lower right', frameon=True, framealpha=0.92)
    ax.grid(True)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_roc_mrsa.pdf'), bbox_inches='tight')
    plt.close()
    print("Saved fig_roc_mrsa.pdf")

    # -----------------------------------------------------------------
    # FIGURE 2: fig_acc_vs_snr.pdf (3-Seed Accuracy vs. Simulated SNR)
    # -----------------------------------------------------------------
    print("Generating Figure 2: fig_acc_vs_snr.pdf (3 seeds)...")
    snr = np.array(NOISE_3SEED['snr_estimates'])

    fig, ax = plt.subplots(figsize=(3.5, 3.0), dpi=300)
    series = [
        ('legacy_cnn',         'Plain CNN (AvgPool)',     '#1f77b4', '-',  'o'),
        ('legacy_cnn_strided', 'Plain CNN (Stride-3)',    '#2ca02c', '-.', '^'),
        ('resnet',             '1D ResNet (Strided/Max)', '#d62728', '--', 's'),
        ('resnet_avgpool',     '1D ResNet (AvgPool)',     '#ff7f0e', ':',  'D'),
    ]
    for key, label, color, ls, mk in series:
        m = np.array(NOISE_3SEED[key]['mean'])
        s = np.array(NOISE_3SEED[key]['sd'])
        ax.errorbar(snr, m, yerr=s, marker=mk, linestyle=ls, color=color,
                    capsize=2.5, lw=1.4, markersize=4.2, label=label)

    ax.set_xlabel('Simulated Signal-to-Noise Ratio (SNR)')
    ax.set_ylabel('30-Isolate Test Accuracy (%)')
    ax.set_title('Robustness to Additive Noise (3 Seeds)', fontweight='bold')
    ax.set_xlim([0.85, 4.35])
    ax.set_ylim([50, 88])
    ax.invert_xaxis()
    ax.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=6.6)
    ax.grid(True)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_acc_vs_snr.pdf'), bbox_inches='tight')
    plt.close()
    print("Saved fig_acc_vs_snr.pdf")

    # -----------------------------------------------------------------
    # FIGURE 3: fig_ft_gain.pdf (3-Seed Domain Adaptation Recovery)
    # -----------------------------------------------------------------
    print("Generating Figure 3: fig_ft_gain.pdf...")

    def extract_ft_gain(runs_dict):
        ep1_accs = []
        test_accs = []
        for s, g in sorted(runs_dict.items()):
            ft = [h for h in g['met']['history'] if h.get('phase') == 'finetune']
            ep1_accs.append(float(ft[0]['train_acc']))
            test_accs.append(float(g['met']['test']['accuracy'] * 100.0))
        return (float(np.mean(ep1_accs)), float(np.std(ep1_accs, ddof=1)),
                float(np.mean(test_accs)), float(np.std(test_accs, ddof=1)))

    p_b_m, p_b_s, p_a_m, p_a_s = extract_ft_gain(cnn_runs)
    r_b_m, r_b_s, r_a_m, r_a_s = extract_ft_gain(res_runs)

    fig, ax = plt.subplots(figsize=(3.5, 3.0), dpi=300)
    models = ['Plain 1D CNN', '1D ResNet']
    before_vals = [p_b_m, r_b_m]
    before_errs = [p_b_s, r_b_s]
    after_vals = [p_a_m, r_a_m]
    after_errs = [p_a_s, r_a_s]

    x = np.arange(len(models))
    width = 0.32

    rects1 = ax.bar(x - width/2, before_vals, width, yerr=before_errs, capsize=3,
                    label='Initial 2 s pass (Ep. 1)', color='#aec7e8', edgecolor='#1f77b4')
    rects2 = ax.bar(x + width/2, after_vals, width, yerr=after_errs, capsize=3,
                    label='After 20-epoch fine-tune', color='#1f77b4', edgecolor='#0b406b')

    for rect, err in zip(rects1, before_errs):
        h = rect.get_height()
        ax.annotate(f'{h:.1f}\u00b1{err:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, h + err),
                    xytext=(0, 2), textcoords="offset points",
                    ha='center', va='bottom', fontsize=6.3)

    for rect, err in zip(rects2, after_errs):
        h = rect.get_height()
        ax.annotate(f'{h:.1f}\u00b1{err:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, h + err),
                    xytext=(0, 2), textcoords="offset points",
                    ha='center', va='bottom', fontsize=6.3, fontweight='bold')

    ax.set_ylabel('Accuracy on 2 s Domain (%)')
    ax.set_title('Domain Transfer Recovery (3 Seeds)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight='semibold')
    ax.set_ylim([0, 102])
    ax.legend(loc='lower right', frameon=True, framealpha=0.92)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_ft_gain.pdf'), bbox_inches='tight')
    plt.close()
    print("Saved fig_ft_gain.pdf")


if __name__ == '__main__':
    generate_all_figures()
