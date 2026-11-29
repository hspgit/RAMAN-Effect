"""Self-check for all 3.2 ablation variants: run with `python tests/test_ablation_models.py`."""
import glob
import os
import sys

import torch

sys.path.append(os.getcwd())
from legacy_baseline.model import LegacyCNN, LegacyCNNWithShortcuts
from src.model import Raman1DCNN


def lengths(model, x):
    """Feature length after every downsampling stage, via forward hooks."""
    out = []
    names = (['stem_down', 'pool', 'layer1', 'layer2', 'layer3', 'layer4'] if isinstance(model, Raman1DCNN)
             else ['pool1', 'pool2', 'pool3', 'pool4', 'pool5', 'conv6'])
    hooks = [getattr(model, n).register_forward_hook(lambda m, i, o: out.append(o.shape[-1])) for n in names]
    model(x)
    for h in hooks:
        h.remove()
    return out


def receptive_field(model, L=1000):
    """Input points that influence the centre unit of the last conv (gradient support), all weights = 1."""
    model = model.double().eval()
    for p in model.parameters():
        torch.nn.init.constant_(p, 0.01)
    feats = {}
    last = model.layer4 if isinstance(model, Raman1DCNN) else model.conv6
    h = last.register_forward_hook(lambda m, i, o: feats.setdefault('f', o))
    x = torch.ones(1, 1, L, dtype=torch.double, requires_grad=True)
    model(x)
    h.remove()
    f = feats['f']
    f[0, :, f.shape[-1] // 2].sum().backward()
    nz = (x.grad[0, 0].abs() > 0).nonzero()
    return int(nz.max() - nz.min() + 1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


x = torch.randn(4, 1, 1000)
cases = {
    'resnet': Raman1DCNN(30),
    'resnet_no_shortcuts': Raman1DCNN(30, use_shortcuts=False),
    'resnet_avgpool': Raman1DCNN(30, avgpool_down=True),
    'legacy_cnn': LegacyCNN(30),
    'legacy_cnn_shortcuts': LegacyCNNWithShortcuts(30),
    'legacy_cnn_strided': LegacyCNN(30, 'strided'),
    'legacy_cnn_allconv': LegacyCNN(30, 'allconv'),
}
info = {}
for name, m in cases.items():
    m.eval()
    assert m(x).shape == (4, 30), name
    info[name] = (n_params(m), lengths(m, x), receptive_field(m))
    print(f"{name:22s} params={info[name][0]:>7,}  lengths={info[name][1]}  RF={info[name][2]}")

assert info['resnet'][0] == info['resnet_avgpool'][0] == 262_510
assert info['resnet_no_shortcuts'][0] == 251_310
assert info['legacy_cnn'][0] == info['legacy_cnn_strided'][0] == 40_446
assert info['legacy_cnn_shortcuts'][0] == 51_830
assert info['legacy_cnn_allconv'][0] == 60_294
assert info['resnet'][1] == info['resnet_no_shortcuts'][1] == info['resnet_avgpool'][1] == [500, 250, 250, 125, 63, 32]
assert (info['legacy_cnn'][1] == info['legacy_cnn_shortcuts'][1] ==
        info['legacy_cnn_strided'][1] == info['legacy_cnn_allconv'][1] == [333, 111, 37, 12, 4, 4])
assert info['legacy_cnn'][2] == info['legacy_cnn_shortcuts'][2] == info['legacy_cnn_allconv'][2] == 878
assert info['legacy_cnn_strided'][2] == 729 and info['resnet_avgpool'][2] == 464

# Original models must still load the paper's checkpoints (no state_dict key change).
for mt, cls in (('resnet', Raman1DCNN), ('legacy_cnn', LegacyCNN)):
    for ck in glob.glob(f'runs/*_{mt}_abl-minmax_only_*/finetuned.pth'):
        cls(30).load_state_dict(torch.load(ck, map_location='cpu', weights_only=True))
print("all checks passed")
