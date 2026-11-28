"""Feedback 3.2 (IV-D claim): test accuracy under added Gaussian noise, every arm, every seed.

Usage (repo root):  venv/Scripts/python.exe Amos/ablation_3_2/noise.py
Noise is added to the min-max normalised test spectra (where the sigma=0.01 training
augmentation acts). One fixed noise draw per sigma (seed 0), shared by every model, so
arms are compared on identical noisy spectra. Writes Amos/ablation_3_2/noise.json.
"""
import json
import os
import statistics as st
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse as A  # noqa: E402  (sets cwd and sys.path to the repo root)

SIGMAS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10]


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    kw = dict(pipeline_spec=A.PIPELINE_VARIANTS['minmax_only'])
    ref = A.RamanDataset('data/X_reference.npy', 'data/y_reference.npy', **kw)
    test = A.RamanDataset('data/X_test.npy', 'data/y_test.npy', label_mapping=ref.label_mapping,
                          require_space=ref.label_space, **kw)
    X = torch.stack([test[i][0] for i in range(len(test))])
    y = torch.tensor([int(test[i][1]) for i in range(len(test))])
    g = torch.Generator().manual_seed(0)
    noisy = {s: X + s * torch.randn(X.shape, generator=g) for s in SIGMAS}

    res = json.load(open(f'{A.OUT}/results.json'))['runs']
    out = {}
    for key, r in res.items():
        if r['arm'].endswith('_repro'):
            continue
        man = json.load(open(f"runs/{r['run_id']}/manifest.json"))['args']
        m = A.BUILD[man['model_type']]().to(dev).eval()
        m.load_state_dict(torch.load(f"runs/{r['run_id']}/finetuned.pth", map_location=dev, weights_only=True))
        with torch.no_grad():
            acc = {s: float((torch.cat([m(xb.to(dev)).argmax(1).cpu() for xb in noisy[s].split(500)]) == y)
                            .float().mean() * 100) for s in SIGMAS}
        out[key] = {'arm': r['arm'], 'seed': r['seed'], 'acc': acc}
        print(key, {s: round(a, 2) for s, a in acc.items()})

    summary = {}
    for arm in dict.fromkeys(v['arm'] for v in out.values()):
        vs = [v['acc'] for v in out.values() if v['arm'] == arm]
        summary[arm] = {str(s): [st.mean(a[s] for a in vs), st.stdev(a[s] for a in vs)] for s in SIGMAS}
        print(f"{arm:15s}", '  '.join(f"{s:.2f}:{m:.1f}±{d:.1f}" for s, (m, d) in
                                      zip(SIGMAS, summary[arm].values())))
    json.dump({'sigmas': SIGMAS, 'noise_seed': 0, 'runs': out, 'summary': summary},
              open(f'{A.OUT}/noise.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
