"""Count parameters and multiply-adds (MACs) for the three models in this repo.

The model classes are read from the project scripts, so nothing is trained and no
dataset or weights are needed. Results are printed and saved to results/.

    python count_complexity.py

One MAC is one multiply plus one add. Bias, activation, normalisation and
element-wise operations are not counted. The sparse-transform branch of Csi-L2O is
listed separately because it does not affect the reconstructed channel.
"""
import ast
import csv
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parent
RATIOS = [64, 32, 16, 8, 4]
DIM = 2048


def load_classes(filename):
    """Run only the class definitions of a script, not its training or test code."""
    tree = ast.parse((ROOT / filename).read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    scope = {'torch': torch, 'nn': nn, 'F': F, 'math': math, 'Na': 32, 'Nt': 32}
    exec(compile(tree, filename, 'exec'), scope)
    return scope


CsiNet = load_classes('SOTA-Baselines-CSI-Feedback-COST2100.py')['CsiNet']
TransNet = load_classes('TransNet-Benchmark-CR16.py')['TransNet']
CsiL2ONetwork = load_classes('Csi-L2O-Full-Training-CR16.py')['CsiL2ONetwork']


def params(*modules):
    return sum(p.numel() for m in modules for p in m.parameters())


def macs(fn):
    # LSTM kernels are left out here and added by lstm_macs().
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        fn()
    flops = {str(op): n for op, n in counter.get_flop_counts()['Global'].items()}
    return sum(n for op, n in flops.items() if 'lstm' not in op) // 2


def lstm_macs(lstm, items):
    """Four gates per layer, each with input-to-hidden and hidden-to-hidden weights."""
    total, size = 0, lstm.input_size
    for _ in range(lstm.num_layers):
        total += 4 * lstm.hidden_size * (size + lstm.hidden_size)
        size = lstm.hidden_size
    return total * items


def count(ratio):
    M = DIM // ratio
    h, s = torch.rand(1, DIM), torch.rand(1, M)
    image = h.view(1, 2, 32, 32)

    c = CsiNet(M).eval()
    yield ('CsiNet', M, params(c.encoder), macs(lambda: c.encoder(image)),
           params(c.decoder_fc, c.decoder_refine),
           macs(lambda: c.decoder_refine(c.decoder_fc(s).view(1, 2, 32, 32))))

    t = TransNet(M).eval()
    # The fused inference path hides operations from the counter, so switch it off.
    torch.backends.mha.set_fastpath_enabled(False)
    yield ('TransNet', M, params(t.encoder_conv, t.encoder_fc),
           macs(lambda: t.encoder_fc(t.encoder_conv(image).flatten(1))),
           params(t.decoder_fc, t.transformer, t.decoder_conv),
           macs(lambda: t.decoder_conv(
               t.transformer(t.decoder_fc(s).view(1, 64, 32)).view(1, 2, 32, 32))))

    n = CsiL2ONetwork(M).eval()
    l2o, W = n.l2o_module, n.encoder_W.weight
    yield ('Csi-L2O', M, params(n.encoder_W), macs(lambda: n.encoder_W(h)),
           params(l2o),
           macs(lambda: l2o(s, W)) + l2o.T * lstm_macs(l2o.lstm, DIM))
    yield ('Csi-L2O sparse branch', M, 0, 0, params(n.sparse_transform),
           macs(lambda: n.sparse_transform(h.view(1, 32, 64))))


def main():
    header = ['ratio', 'model', 'M', 'encoder_params', 'encoder_macs',
              'decoder_params', 'decoder_macs']
    rows = [[f'1/{r}', name, M, ep, em, dp, dm]
            for r in RATIOS for name, M, ep, em, dp, dm in count(r)]

    print(f"{'ratio':<6}{'model':<23}{'enc params':>11}{'enc MACs':>12}"
          f"{'dec params':>12}{'dec MACs':>13}")
    for ratio, name, _, ep, em, dp, dm in rows:
        print(f'{ratio:<6}{name:<23}{ep:>11,}{em:>12,}{dp:>12,}{dm:>13,}')
    print('\nThe Csi-L2O decoder also needs the encoder matrix W, '
          'which is counted once, under the encoder.')

    out = ROOT / 'results' / 'complexity.csv'
    out.parent.mkdir(exist_ok=True)
    with out.open('w', newline='') as f:
        csv.writer(f).writerows([header, *rows])
    print(f'Saved {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
