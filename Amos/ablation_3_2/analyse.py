"""Analyse the feedback-3.2 ablation runs against the paper's canonical baselines.

Usage (repo root):  venv/Scripts/python.exe Amos/ablation_3_2/analyse.py
Writes Amos/ablation_3_2/results.json and per-run test logits (logits_<run_id>.npy).

For every run it reloads finetuned.pth (test logits -> treatment accuracy, MRSA/MSSA AUC)
and reference.pth (clean, eval-mode loss on the exact pre-training train/val split, for 3.3).
"""
import glob
import json
import os
import statistics as st
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from legacy_baseline.model import LegacyCNN  # noqa: E402
from src.dataset import PIPELINE_VARIANTS, RamanDataset  # noqa: E402
from src.model import Raman1DCNN  # noqa: E402
from src.repro import make_generator  # noqa: E402

OUT = os.path.join(ROOT, 'Amos', 'ablation_3_2')
BUILD = {
    'resnet': lambda: Raman1DCNN(30),
    'resnet_avgpool': lambda: Raman1DCNN(30, avgpool_down=True),
    'legacy_cnn': lambda: LegacyCNN(30),
    'legacy_cnn_strided': lambda: LegacyCNN(30, 'strided'),
    'legacy_cnn_allconv': lambda: LegacyCNN(30, 'allconv'),
}
# (model_type, tag) -> arm name;  arm -> the arm it is a single-factor change of
ARMS = {
    ('resnet', 'abl-minmax_only'): 'resnet',
    ('legacy_cnn', 'abl-minmax_only'): 'plain',
    ('resnet_avgpool', 'abl32-minmax_only'): 'resnet_avgpool',
    ('legacy_cnn_strided', 'abl32-minmax_only'): 'plain_strided',
    ('legacy_cnn_allconv', 'abl32-minmax_only'): 'plain_allconv',
    ('resnet', 'repro-minmax_only'): 'resnet_repro',
    ('legacy_cnn', 'repro-minmax_only'): 'plain_repro',
}
PARENT = {'resnet_avgpool': 'resnet', 'plain_strided': 'plain', 'plain_allconv': 'plain',
          'resnet_repro': 'resnet', 'plain_repro': 'plain'}

# Ho et al. bacteria-ID config.py (ATCC_GROUPINGS): isolate index -> empiric treatment group
TREAT = {3: 0, 4: 0, 9: 0, 10: 0, 2: 0, 8: 0, 11: 0, 22: 0, 12: 2, 13: 2, 14: 3, 18: 3, 15: 3,
         20: 3, 21: 3, 16: 3, 17: 3, 23: 4, 24: 4, 26: 5, 27: 5, 28: 5, 29: 5, 25: 5, 6: 5,
         7: 5, 5: 6, 19: 1, 0: 7, 1: 7}
MRSA, MSSA = [16, 17], [14, 15, 18]


def auc(score, pos):
    """ROC AUC by the rank-sum (Mann-Whitney) identity, ties counted half."""
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mcnemar(ca, cb):
    from scipy.stats import chi2
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    x2 = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return b, c, x2, float(chi2.sf(x2, 1))


def paired_t(d):
    from scipy.stats import t
    n, m, s = len(d), st.mean(d), st.stdev(d)
    se = s / n ** 0.5
    return {'mean': m, 'sd': s, 'lo': m - t.ppf(.975, n - 1) * se, 'hi': m + t.ppf(.975, n - 1) * se,
            'p': float(2 * t.sf(abs(m / se), n - 1)) if se else 0.0}


@torch.no_grad()
def run_model(model, loader, dev):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        out.append(model(x.to(dev)).float().cpu())
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    kw = dict(pipeline_spec=PIPELINE_VARIANTS['minmax_only'])
    ref = RamanDataset('data/X_reference.npy', 'data/y_reference.npy', **kw)
    test = RamanDataset('data/X_test.npy', 'data/y_test.npy', label_mapping=ref.label_mapping,
                        require_space=ref.label_space, **kw)
    assert ref.label_mapping == {i: i for i in range(30)}, 'label index != isolate id'
    test_loader = DataLoader(test, batch_size=256)
    treat = np.array([TREAT[i] for i in range(30)])

    runs = {}
    for d in sorted(glob.glob('runs/*')):
        try:
            man = json.load(open(f'{d}/manifest.json'))
            met = json.load(open(f'{d}/metrics.json'))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        a = man['args']
        arm = ARMS.get((a['model_type'], a.get('tag')))
        if arm is None or not met.get('test') or not os.path.exists(f'{d}/finetuned.pth'):
            continue
        runs[(arm, a['seed'])] = (d, a, met)  # sorted dirs: latest run of an arm+seed wins

    rows = {}
    for (arm, seed), (d, a, met) in sorted(runs.items()):
        rid = os.path.basename(d)
        m = BUILD[a['model_type']]().to(dev)
        m.load_state_dict(torch.load(f'{d}/finetuned.pth', map_location=dev, weights_only=True))
        logits, y = run_model(m, test_loader, dev)
        np.save(f'{OUT}/logits_{rid}.npy', logits.numpy())
        y = y.numpy()
        p = F.softmax(logits, 1).numpy()
        saved = np.load(f'{d}/test_y_pred.npy')
        assert (p.argmax(1) == saved).mean() > 0.995, f'{rid}: reloaded model disagrees with saved preds'
        pred = saved  # discrete metrics from the run's own single test pass; logits only for AUC

        sa = np.isin(y, MRSA + MSSA)
        pos = np.isin(y[sa], MRSA)
        cond = p[sa][:, MRSA].sum(1) / p[sa][:, MRSA + MSSA].sum(1)     # P(MRSA | S. aureus)
        call = np.isin(pred[sa], MRSA)                                  # 30-way argmax says MRSA
        sub = np.array(MRSA + MSSA)[p[sa][:, MRSA + MSSA].argmax(1)]    # argmax over the 5 S. aureus
        call5 = np.isin(sub, MRSA)

        # 3.3: clean (eval-mode, un-augmented) loss on the exact pre-training split, best checkpoint
        m.load_state_dict(torch.load(f'{d}/reference.pth', map_location=dev, weights_only=True))
        n_val = int(a['val_split'] * len(ref))
        tr, va = random_split(ref, [len(ref) - n_val, n_val], generator=make_generator(a['seed']))
        clean = {}
        for name, ds in (('train', tr), ('val', va)):
            lg, yy = run_model(m, DataLoader(ds, batch_size=512), dev)
            clean[name] = {'loss': F.cross_entropy(lg, yy).item(),
                           'acc': (lg.argmax(1) == yy).float().mean().item() * 100}

        hist = [h for h in met['history'] if h['phase'] == 'pretrain']
        best = min(hist, key=lambda h: h['val_loss'])
        rows[f'{arm}|{seed}'] = {
            'arm': arm, 'seed': seed, 'run_id': rid, 'params': met['setup']['param_count'],
            'acc': met['test']['accuracy'] * 100, 'macro_f1': met['test']['macro_f1'] * 100,
            'treat_acc': float((treat[pred] == treat[y]).mean() * 100),
            'mrsa_auc': auc(cond, pos),
            'mrsa_acc_30way': float((call == pos).mean() * 100),
            'mrsa_sens_30way': float(call[pos].mean() * 100),
            'mrsa_spec_30way': float((~call[~pos]).mean() * 100),
            'mrsa_acc_5way': float((call5 == pos).mean() * 100),
            'stopped_epoch': met['pretrain_summary']['stopped_epoch'],
            'best_epoch': best['epoch'], 'best_val_loss': best['val_loss'],
            'logged_train_loss_at_best': best['train_loss'],
            'clean_train_loss': clean['train']['loss'], 'clean_train_acc': clean['train']['acc'],
            'clean_val_loss': clean['val']['loss'], 'clean_val_acc': clean['val']['acc'],
            'ft_epoch1_train_acc': next(h['train_acc'] for h in met['history'] if h['phase'] == 'finetune'),
            'correct': (pred == y).tolist(),
        }
        r = rows[f'{arm}|{seed}']
        print(f"{arm:15s} s{seed} acc {r['acc']:.2f} f1 {r['macro_f1']:.2f} treat {r['treat_acc']:.2f} "
              f"auc {r['mrsa_auc']:.3f} mrsa30 {r['mrsa_acc_30way']:.1f} stop {r['stopped_epoch']} "
              f"clean tr/va loss {r['clean_train_loss']:.3f}/{r['clean_val_loss']:.3f}")

    keys = ['acc', 'macro_f1', 'treat_acc', 'mrsa_auc', 'mrsa_acc_30way', 'mrsa_sens_30way',
            'mrsa_spec_30way', 'mrsa_acc_5way', 'best_val_loss', 'clean_train_loss',
            'clean_val_loss', 'clean_train_acc', 'clean_val_acc', 'logged_train_loss_at_best']
    summary, paired = {}, {}
    for arm in dict.fromkeys(r['arm'] for r in rows.values()):
        rs = [r for r in rows.values() if r['arm'] == arm]
        summary[arm] = {'n': len(rs), 'params': rs[0]['params'],
                        **{k: [st.mean(r[k] for r in rs), st.stdev(r[k] for r in rs) if len(rs) > 1 else 0.0]
                           for k in keys}}
        par = PARENT.get(arm)
        if par:
            per_seed = []
            for r in rs:
                q = rows.get(f"{par}|{r['seed']}")
                if q:
                    b, c, x2, pv = mcnemar(np.array(r['correct']), np.array(q['correct']))
                    per_seed.append({'seed': r['seed'], 'delta_acc': r['acc'] - q['acc'],
                                     'b_variant_only': b, 'c_parent_only': c, 'chi2': x2, 'p': pv})
            paired[f'{arm}_vs_{par}'] = {
                'per_seed': per_seed,
                't': paired_t([s['delta_acc'] for s in per_seed]) if len(per_seed) > 1 else None}

    for r in rows.values():
        r.pop('correct')
    json.dump({'runs': rows, 'summary': summary, 'paired': paired},
              open(f'{OUT}/results.json', 'w'), indent=1)
    for arm, s in summary.items():
        print(f"{arm:15s} n={s['n']} acc {s['acc'][0]:.2f}±{s['acc'][1]:.2f} "
              f"treat {s['treat_acc'][0]:.2f}±{s['treat_acc'][1]:.2f} auc {s['mrsa_auc'][0]:.3f}±{s['mrsa_auc'][1]:.3f}")
    for k, v in paired.items():
        print(k, [(s['seed'], round(s['delta_acc'], 2), s['b_variant_only'], s['c_parent_only'],
                   f"{s['p']:.1e}") for s in v['per_seed']], v['t'])


if __name__ == '__main__':
    main()
