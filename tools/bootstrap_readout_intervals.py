"""Bootstrap intervals for archived fixed-50 TEST scores; no model inference or training.

Reads the per-event TEST score matrices already archived in this repository and reports
percentile intervals for the four-corpus mean Top-k balanced accuracy and for paired
differences between readouts fitted on the same frozen features.  Resampling units are
whole sentences within each corpus (a cluster bootstrap), because word windows inside a
sentence are processed jointly and are not independent.  The same resampled sentences are
used for every method, so differences are paired.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/paper_revision_20261118/bootstrap-intervals.json'
CORPORA = ['Sherlock1', 'TIMIT', 'MOCHATIMIT', 'TheMoth']
SOURCES = {
    'similarity_6ep': 'experiments/current_checkpoint_test/baseline/after-006/test-scores.npz',
    'e2': 'experiments/test_completion/joint_e2/test-scores.npz',
    'e3': 'experiments/joint_versions/primary/e3/joint_all/test-scores.npz',
    'e6': 'experiments/joint_e6/v3/test-scores.npz',
    'e8': 'experiments/joint_versions/e8/joint_all/test-scores.npz',
    'e9': 'experiments/joint_e9/v3/test-scores.npz',
    'e11': 'experiments/joint_e11/v1/test-scores.npz',
}
REPLICATES = 10000
SEED = 20261118


def hits_at(scores, labels, k):
    order = np.argsort(-scores, axis=1, kind='stable')
    return (order[:, :k] == labels[:, None]).any(axis=1)


def corpus_mean(hit, labels, corpus, weights=None):
    """Equal-weight mean over corpora of the class-balanced hit rate."""
    values = []
    for c in range(len(CORPORA)):
        in_c = corpus == c
        w = np.ones(in_c.sum()) if weights is None else weights[in_c]
        num = np.bincount(labels[in_c], weights=w * hit[in_c], minlength=50)
        den = np.bincount(labels[in_c], weights=w, minlength=50)
        present = den > 0
        values.append(float(np.mean(num[present] / den[present])))
    return float(np.mean(values)), values


def interval(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


def basic_interval(samples, estimate):
    """Reflected (basic) bootstrap interval, which corrects the upward shift of the replicates."""
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(2 * estimate - hi), float(2 * estimate - lo)]


def main():
    arrays, digests, reference = {}, {}, None
    for name, rel in SOURCES.items():
        path = ROOT / rel
        digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as z:
            words = z['candidate_words'].astype(str).tolist()
            targets = z['target_word'].astype(str)
            labels = np.asarray([words.index(t) for t in targets])
            key = (z['task'].astype(str), z['session'].astype(str), z['sentenceidx'], z['wordidx'])
            if reference is None:
                reference = (words, labels, key)
            assert words == reference[0] and np.array_equal(labels, reference[1])
            assert all(np.array_equal(a, b) for a, b in zip(key, reference[2], strict=True)), name
            arrays[name] = z['class_scores']
            arrays[name].flags.writeable = False
    words, labels, (task, session, sentence, _) = reference
    # Label-free diagnostic: give every candidate the same mean and spread of similarity score
    # over the TEST events.  It uses no labels and equalizes how often candidates are nominated.
    raw = arrays['similarity_6ep']
    arrays['similarity_6ep_standardized'] = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    corpus = np.asarray([CORPORA.index(t) for t in task])
    cluster_names = np.char.add(np.char.add(np.char.add(task, '|'), np.char.add(session, '|')), sentence.astype(str))
    _, cluster = np.unique(cluster_names, return_inverse=True)

    point = {}
    hit = {}
    for name, scores in arrays.items():
        hit[name] = {k: hits_at(scores, labels, k).astype(float) for k in (1, 5, 10)}
        point[name] = {}
        for k in (1, 5, 10):
            mean, per = corpus_mean(hit[name][k], labels, corpus)
            point[name][f'top{k}'] = {'mean': mean, 'per_corpus': dict(zip(CORPORA, per, strict=True))}

    rng = np.random.default_rng(SEED)
    cluster_corpus = np.zeros(cluster.max() + 1, dtype=int)
    cluster_corpus[cluster] = corpus
    samples = {name: {k: np.empty(REPLICATES) for k in (1, 5, 10)} for name in arrays}
    for r in range(REPLICATES):
        counts = np.zeros(len(cluster_corpus))
        for c in range(len(CORPORA)):
            ids = np.flatnonzero(cluster_corpus == c)
            drawn = rng.choice(ids, size=len(ids), replace=True)
            counts += np.bincount(drawn, minlength=len(counts))
        weights = counts[cluster]
        for name in arrays:
            for k in (1, 5, 10):
                samples[name][k][r] = corpus_mean(hit[name][k], labels, corpus, weights)[0]

    result = {
        'description': 'Sentence-cluster bootstrap of archived fixed-50 TEST scores; no inference or training.',
        'replicates': REPLICATES, 'seed': SEED, 'interval': 'percentile 95%',
        'events': int(len(labels)),
        'events_per_corpus': {n: int((corpus == i).sum()) for i, n in enumerate(CORPORA)},
        'classes_per_corpus': {n: int(len(np.unique(labels[corpus == i]))) for i, n in enumerate(CORPORA)},
        'sentence_clusters_per_corpus': {n: int((cluster_corpus == i).sum()) for i, n in enumerate(CORPORA)},
        'chance': {'top1': 1 / 50, 'top5': 5 / 50, 'top10': 10 / 50},
        'source_sha256': digests, 'methods': {}, 'paired_differences_top10': {},
    }
    for name in arrays:
        result['methods'][name] = {
            f'top{k}': {**point[name][f'top{k}'], 'ci95': interval(samples[name][k])} for k in (1, 5, 10)}
    for a, b in [('e3', 'e2'), ('e3', 'similarity_6ep'), ('e2', 'similarity_6ep'),
                 ('similarity_6ep_standardized', 'similarity_6ep'),
                 ('e8', 'e2'),
                 ('e6', 'e3'), ('e8', 'e3'), ('e9', 'e3'), ('e11', 'e3')]:
        diff = samples[a][10] - samples[b][10]
        estimate = point[a]['top10']['mean'] - point[b]['top10']['mean']
        result['paired_differences_top10'][f'{a}_minus_{b}'] = {
            'difference': estimate, 'ci95': interval(diff), 'basic_ci95': basic_interval(diff, estimate),
            'bootstrap_median': float(np.median(diff)),
            'fraction_of_replicates_above_zero': float(np.mean(diff > 0))}
    result['paired_differences_e3_minus_similarity_6ep'] = {}
    for k in (1, 5, 10):
        diff = samples['e3'][k] - samples['similarity_6ep'][k]
        estimate = point['e3'][f'top{k}']['mean'] - point['similarity_6ep'][f'top{k}']['mean']
        result['paired_differences_e3_minus_similarity_6ep'][f'top{k}'] = {
            'difference': estimate, 'ci95': interval(diff), 'basic_ci95': basic_interval(diff, estimate),
            'bootstrap_median': float(np.median(diff))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
