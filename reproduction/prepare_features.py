"""Prepare E3 and grouped T5 inputs from deterministic backbone feature exports."""
import argparse
import json
from pathlib import Path
import numpy as np
from meg2text.readout import BalancedLinearReadout, l2_normalize


def prepare(features, offsets, head, output):
    words = json.loads(Path(__file__).with_name('candidates.json').read_text())
    with np.load(features, allow_pickle=False) as z:
        x = l2_normalize(z['predicted_embeddings'])
        targets = z['target_word'].astype(str)
        labels = np.asarray([words.index(w) if w in words else -1 for w in targets])
        tasks = z['task'].astype(str)
    if x.ndim != 2 or x.shape[1] != 1024 or not np.isfinite(x).all():
        raise ValueError('Expected finite [rows, 1024] backbone features')
    if targets.shape != (len(x),) or tasks.shape != (len(x),):
        raise ValueError('Feature rows and metadata must align')
    rows = np.flatnonzero(labels >= 0)
    if not len(rows):
        raise ValueError('No fixed-candidate examples found in feature export')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / 'readout.npz', features=x[rows], labels=labels[rows], tasks=tasks[rows])
    if offsets is None:
        return
    boundaries = np.load(offsets, allow_pickle=False)
    if boundaries.ndim != 1 or len(boundaries) < 2 or boundaries.dtype.kind not in 'iu':
        raise ValueError('Group offsets must be a one-dimensional integer array')
    lengths = np.diff(boundaries)
    if boundaries[0] != 0 or boundaries[-1] != len(x) or not np.all((lengths > 0) & (lengths <= 50)):
        raise ValueError('Group offsets must describe the original nonempty groups of at most 50 words')
    g = np.searchsorted(boundaries, rows, side='right') - 1
    positions = rows - boundaries[g]
    context = np.zeros((len(lengths), 50, 1024), dtype=np.float32)
    for i,(lo,hi) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        context[i,:hi-lo] = x[lo:hi].astype(np.float32) * 32
    model = BalancedLinearReadout.load(head)
    if model.candidate_words != words:
        raise ValueError('Readout candidate order differs')
    task_names = ['Sherlock1','TIMIT','MOCHATIMIT','TheMoth']
    task_ids = np.asarray([0 if t.startswith('Sherlock') else task_names.index(t) for t in tasks[rows]], dtype=np.int8)
    arrays = dict(context=context, lengths=lengths.astype(np.int64),
        target_rows=np.stack([g,positions,rows],1).astype(np.int64), labels=labels[rows], task_ids=task_ids,
        base=x[rows] @ model.coefficients + model.bias)
    for name,array in arrays.items():
        np.save(output / f'{name}.npy', array, allow_pickle=False)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',required=True)
    p.add_argument('--offsets')
    p.add_argument('--head',help='Selected E3 NPZ; required with --offsets')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if a.offsets and not a.head: p.error('--offsets requires --head')
    prepare(a.features,a.offsets,a.head,a.output)
