"""Evaluate a frozen E3 or T5-fused checkpoint without fitting on TEST."""
import argparse
import json
from pathlib import Path

import numpy as np
from meg2text.metrics import CORPORA, four_corpus_score
from meg2text.readout import BalancedLinearReadout


def score_readout(test, checkpoint):
    model = BalancedLinearReadout.load(checkpoint)
    with np.load(test, allow_pickle=False) as data:
        scores = model.decision_function(data['features'])
        labels = data['labels'].copy()
        tasks = data['tasks'].astype(str)
    return scores, labels, tasks, model.candidate_words


def score_t5(test, checkpoint, weights):
    import torch
    from transformers import AutoTokenizer
    from reproduction import t5_model
    from reproduction.train_t5 import Dataset, predict

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('T5 evaluation requires a CUDA GPU with BF16 support')
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    alpha = float(state['alpha'])
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError('Checkpoint fusion coefficient must be finite and nonnegative')
    words = json.loads(Path(__file__).with_name('candidates.json').read_text())
    trie = t5_model.build_trie(AutoTokenizer.from_pretrained(weights, local_files_only=True), words)
    decoder = t5_model.load_decoder(weights).to(device)
    model = t5_model.Adapter().to(device)
    model.load_state_dict(state['model'], strict=True)
    data = Dataset(test)
    logp = predict(model, decoder, data, trie, state['arm'], device)
    scores = data.arrays['base'] + alpha * (logp - logp.mean(1, keepdims=True))
    tasks = np.asarray(CORPORA)[data.arrays['task_ids']]
    return scores, data.labels, tasks, words


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['e3', 't5'], required=True)
    p.add_argument('--test', required=True, help='E3 readout.npz or prepared T5 directory')
    p.add_argument('--checkpoint', required=True, help='Frozen selected.npz or selected.pt')
    p.add_argument('--weights', help='Local T5-large directory; required for t5')
    p.add_argument('--output', required=True, help='New directory for metrics and score matrix')
    a = p.parse_args(argv)
    if a.method == 't5' and not a.weights:
        p.error('--method t5 requires --weights')
    out = Path(a.output)
    if out.exists():
        p.error('--output must be a new directory')
    scores, labels, tasks, words = (score_readout(a.test, a.checkpoint) if a.method == 'e3'
        else score_t5(a.test, a.checkpoint, a.weights))
    result = four_corpus_score(scores, labels, tasks, k=10)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / 'test-scores.npz', class_scores=scores, candidate_words=np.asarray(words),
             target_word=np.asarray(words)[labels], task=tasks)
    (out / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
