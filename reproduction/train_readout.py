"""Fit E3 on frozen features; select regularization on pooled balanced VAL Top-10."""
import argparse
import json
from pathlib import Path

import numpy as np
from meg2text.readout import BalancedLinearReadout
from meg2text.metrics import balanced_topk_accuracy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', required=True, help='NPZ: features[N,1024], labels[N]')
    p.add_argument('--validation', required=True, help='NPZ with the same schema')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    words = json.loads(Path(__file__).with_name('candidates.json').read_text())
    with np.load(args.train) as train, np.load(args.validation) as val:
        best = None
        trials = []
        for lam in [1e-6, 1e-5, 1e-4]:
            model = BalancedLinearReadout(l2=lam).fit(train['features'], train['labels'], n_classes=50)
            model.candidate_words = words
            score = balanced_topk_accuracy(model.decision_function(val['features']), val['labels'], k=10)
            trials.append({'lambda': lam, 'validation_balanced_top10': score})
            model.save(out / f'head-{lam:g}.npz')
            if best is None or (score, lam) > best[0]:
                best = ((score, lam), model)
        best[1].save(out / 'selected.npz')
    (out / 'selection.json').write_text(json.dumps(trials, indent=2) + '\n')


if __name__ == '__main__':
    main()
