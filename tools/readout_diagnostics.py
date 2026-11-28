"""Diagnostics of the similarity and fitted readouts from archived per-event TEST scores.

No model is run.  The script asks three questions that the archived score matrices can answer:

1. Does each readout's score for a candidate separate that candidate's events from the rest?
   The one-versus-rest AUROC of a score column is unchanged by any per-candidate offset or scale,
   so it separates "the scores carry the information but are offset" from "the scores do not
   carry it".
2. Do corrections that keep the text-embedding weights repair similarity scoring?  Label-free:
   per-candidate standardization, CSLS and the inverted softmax, and a log-prior adjustment
   (hyperparameters of the last three scanned on TEST, so their best values are optimistic).
   With labels: a temperature and fifty biases fitted by cross-entropy, and fifty offsets chosen
   to maximize the metric itself, each fitted on half of the TEST sentences and applied to the
   other half (two-fold cross-fitting over random splits).  The metric-maximizing offsets are
   also reported in-sample, as a measure of how far fifty offsets can overfit these events.
3. Which events change?  Counts of events entering and leaving the Top-10, and band means with
   the six classes that similarity scoring never ranks correctly set aside.

Similarity scores come from the later backbone checkpoint, the only one with per-event scores.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import bootstrap_readout_intervals as boot  # noqa: E402

OUT = ROOT / 'experiments/paper_revision_20261118/readout-diagnostics.json'
SOURCES = {'similarity': boot.SOURCES['similarity_6ep'], 'squared_loss': boot.SOURCES['e2'],
           'cross_entropy': boot.SOURCES['e3']}
SPLITS, ORACLE_SPLITS, SEED = 20, 5, 20261120


def auroc(column, positive):
    ranks = rankdata(column)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fit_offsets(scores, labels, weights, penalty=1e-3):
    """Weighted cross-entropy fit of one temperature and fifty biases on fixed scores.

    ``weights`` are per-event weights; ``penalty`` multiplies the sum of squared biases, which keeps
    the bias of a class that is absent from the fitting half finite.
    """
    weights = weights / weights.sum()
    rows = np.arange(len(labels))

    def objective(params):
        tau, bias = np.exp(params[0]), params[1:]
        logits = tau * scores + bias
        logits = logits - logits.max(axis=1, keepdims=True)
        log_prob = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        grad = np.exp(log_prob) * weights[:, None]
        grad[rows, labels] -= weights
        loss = -(weights * log_prob[rows, labels]).sum() + penalty * np.sum(bias ** 2)
        return loss, np.concatenate([[(grad * scores).sum() * tau], grad.sum(axis=0) + 2 * penalty * bias])

    start = np.zeros(51)
    start[0] = np.log(30.0)
    return minimize(objective, start, jac=True, method='L-BFGS-B').x


def csls(scores, k):
    """Cross-domain similarity local scaling over the TEST events and the fifty candidates."""
    per_event = np.sort(scores, axis=1)[:, -k:].mean(axis=1, keepdims=True)
    per_candidate = np.sort(scores, axis=0)[-k:, :].mean(axis=0, keepdims=True)
    return 2 * scores - per_event - per_candidate


def inverted_softmax(scores, beta):
    """Normalize each candidate's scores over the TEST events."""
    logits = beta * scores
    logits = logits - logits.max(axis=0, keepdims=True)
    return np.exp(logits) / np.exp(logits).sum(axis=0, keepdims=True)


def metric_offsets(scores, metric, sweeps=3, start=None):
    """Greedy coordinate ascent over fifty per-candidate offsets to maximize ``metric``.

    The search is local, so its result depends on ``start`` (zero offsets by default).
    """
    grid = np.linspace(-3, 3, 25) * scores.std()
    offsets = np.zeros(scores.shape[1]) if start is None else np.array(start, dtype=float)
    best = metric(scores + offsets)
    for _ in range(sweeps):
        for k in range(scores.shape[1]):
            base, values = offsets[k], []
            for step in grid:
                offsets[k] = base + step
                values.append(metric(scores + offsets))
            top = int(np.argmax(values))
            if values[top] > best + 1e-12:
                best, offsets[k] = values[top], base + grid[top]
            else:
                offsets[k] = base
    return offsets


def main():
    counts_path = ROOT / 'experiments/joint_versions/primary/e3/joint_all/class-counts.json'
    class_counts = json.loads(counts_path.read_text(encoding='utf-8'))
    candidates = json.loads((ROOT / 'reproduction/candidates.json').read_text(encoding='utf-8'))
    if class_counts['candidate_words'] != candidates:
        raise ValueError('Archived class counts use a different candidate order')
    train = np.asarray(class_counts['training_class_counts'])
    if train.shape != (50,) or not np.all(train > 0):
        raise ValueError('Archived class counts must contain 50 positive counts')
    scores = {}
    for name, rel in SOURCES.items():
        with np.load(ROOT / rel, allow_pickle=False) as z:
            words = z['candidate_words'].astype(str).tolist()
            labels = np.asarray([words.index(t) for t in z['target_word'].astype(str)])
            task, session, sentence = z['task'].astype(str), z['session'].astype(str), z['sentenceidx']
            scores[name] = z['class_scores']
    corpus = np.asarray([boot.CORPORA.index(t) for t in task])
    order = np.argsort(-train, kind='stable')

    def mean_top(matrix, k=10):
        return boot.corpus_mean(boot.hits_at(matrix, labels, k).astype(float), labels, corpus)[0]

    def class_hit_rates(matrix):
        hit = boot.hits_at(matrix, labels, 10)
        return np.asarray([hit[labels == c].mean() for c in range(50)])

    hits = {name: boot.hits_at(matrix, labels, 10) for name, matrix in scores.items()}
    per_class_hit = {name: np.asarray([h[labels == c].mean() for c in range(50)]) for name, h in hits.items()}
    area = {name: np.asarray([auroc(matrix[:, c], labels == c) for c in range(50)])
            for name, matrix in scores.items()}
    six = np.flatnonzero(per_class_hit['similarity'] == 0)
    others = np.setdiff1d(np.arange(50), six)
    result = {
        'description': 'Diagnostics from archived per-event TEST scores; similarity scores are from the later checkpoint.',
        'classes_never_ranked_correctly_by_similarity': [words[c] for c in six],
        'auroc': {name: {'macro': float(a.mean()), 'six_classes': float(a[six].mean()),
                         'other_44_classes': float(a[others].mean())} for name, a in area.items()},
        'top10_hit_rate_of_six_classes': {name: {words[c]: float(per_class_hit[name][c]) for c in six}
                                          for name in scores},
    }

    bands = {'frequent10': order[:10], 'middle30': order[10:40], 'rare10': order[40:]}
    result['band_means_excluding_six_classes'] = {
        name: {band: float(per_class_hit[name][np.setdiff1d(idx, six)].mean()) for band, idx in bands.items()}
        for name in scores}
    result['band_sizes_excluding_six_classes'] = {band: int(len(np.setdiff1d(idx, six))) for band, idx in bands.items()}
    gained = hits['cross_entropy'] & ~hits['similarity']
    lost = hits['similarity'] & ~hits['cross_entropy']
    in_six = np.isin(labels, six)
    result['events_changing_top10_membership'] = {
        'enter': int(gained.sum()), 'leave': int(lost.sum()), 'events': int(len(labels)),
        'enter_in_six_classes': int((gained & in_six).sum()), 'leave_in_six_classes': int((lost & in_six).sum()),
        'events_of_six_classes': int(in_six.sum())}

    similarity = scores['similarity']
    column_mean = similarity.mean(axis=0)
    result['similarity_column_mean_rank_low_to_high'] = {
        words[c]: int((column_mean < column_mean[c]).sum()) + 1 for c in list(six) + [words.index('were')]}

    def summary(matrix):
        rates = class_hit_rates(matrix)
        top = np.argsort(-matrix, axis=1, kind='stable')[:, :10]
        nominated = np.bincount(top.ravel(), minlength=50) / len(labels)
        return {'mean': mean_top(matrix), 'hit_rate_per_six_class': {words[c]: float(rates[c]) for c in six},
                'hit_rate_six_classes': float(rates[six].mean()),
                'hit_rate_other_44_classes': float(rates[others].mean()),
                'nomination_min': float(nominated.min()), 'nomination_max': float(nominated.max())}

    def average(rows):
        return {key: float(np.mean([r[key] for r in rows])) for key in ('mean', 'hit_rate_six_classes',
                                                                       'hit_rate_other_44_classes')}

    # Cross-fitting folds: sentences within corpus.
    names = np.char.add(np.char.add(np.char.add(task, '|'), np.char.add(session, '|')), sentence.astype(str))
    _, cluster = np.unique(names, return_inverse=True)
    cluster_corpus = np.zeros(cluster.max() + 1, dtype=int)
    cluster_corpus[cluster] = corpus
    weights = 1.0 / train[labels]
    rng = np.random.default_rng(SEED)

    def random_folds():
        fold = np.zeros(len(cluster_corpus), dtype=int)
        for c in range(len(boot.CORPORA)):
            ids = np.flatnonzero(cluster_corpus == c)
            rng.shuffle(ids)
            fold[ids[::2]] = 1
        return fold[cluster]

    def subset_metric(index):
        y, c = labels[index], corpus[index]
        return lambda matrix: boot.corpus_mean(boot.hits_at(matrix, y, 10).astype(float), y, c)[0]

    sensitivity = {(scheme, penalty): [] for scheme in ('training_counts', 'balanced_in_fold')
                   for penalty in (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)}
    crossfit, oracle = [], []
    for split in range(SPLITS):
        event_fold = random_folds()
        adjusted = np.zeros_like(similarity)
        for k in (0, 1):
            params = fit_offsets(similarity[event_fold != k], labels[event_fold != k], weights[event_fold != k])
            adjusted[event_fold == k] = np.exp(params[0]) * similarity[event_fold == k] + params[1:]
        crossfit.append(summary(adjusted))
        for (scheme, penalty), values in sensitivity.items():
            adjusted = np.zeros_like(similarity)
            for k in (0, 1):
                index = event_fold != k
                if scheme == 'training_counts':
                    w = weights[index]
                else:
                    w = 1.0 / np.bincount(labels[index], minlength=50)[labels[index]]
                params = fit_offsets(similarity[index], labels[index], w, penalty)
                adjusted[event_fold == k] = np.exp(params[0]) * similarity[event_fold == k] + params[1:]
            values.append(mean_top(adjusted))
        if split < ORACLE_SPLITS:
            adjusted = np.zeros_like(similarity)
            for k in (0, 1):
                index = event_fold != k
                adjusted[event_fold == k] = similarity[event_fold == k] + metric_offsets(similarity[index],
                                                                                         subset_metric(index))
            oracle.append(summary(adjusted))
    in_sample = similarity + metric_offsets(similarity, mean_top, sweeps=6)
    # The same search from other starting points, to show that the in-sample result is a local optimum.
    column_log_sum = {beta: np.log(np.exp(beta * (similarity - similarity.max(axis=0))).sum(axis=0)) / beta
                      + similarity.max(axis=0) for beta in (100, 200)}
    starts = {'inverted_softmax_beta100': -column_log_sum[100], 'inverted_softmax_beta200': -column_log_sum[200],
              'minus_column_mean': -similarity.mean(axis=0)}
    in_sample_other_starts = {name: summary(similarity + metric_offsets(similarity, mean_top, sweeps=6, start=start))
                              for name, start in starts.items()}
    prior = np.log(train / train.sum())
    prior_grid = {(tau, strength): tau * similarity + strength * prior
                  for tau in (20, 50, 80, 120, 200) for strength in (0.25, 0.5, 1.0)}
    csls_grid = {k: csls(similarity, k) for k in (5, 10, 50, 100)}
    softmax_grid = {beta: inverted_softmax(similarity, beta) for beta in (10, 30, 60, 100, 150, 200, 250, 300, 400)}

    def best(grid):
        key = max(grid, key=lambda g: mean_top(grid[g]))
        distinct = len({tuple(np.argsort(-m, axis=1, kind='stable')[:, :10].ravel()) for m in grid.values()})
        return {'setting': key if isinstance(key, (int, float)) else list(key), 'settings': len(grid),
                'distinct_top10_rankings': distinct, **summary(grid[key])}

    standardized = (similarity - similarity.mean(axis=0)) / similarity.std(axis=0)
    result['corrections_keeping_text_embedding_weights'] = {
        'similarity': summary(similarity),
        'standardization': summary(standardized),
        'csls_best_on_test': best(csls_grid),
        'inverted_softmax_best_on_test': best(softmax_grid),
        'log_prior_best_on_test': best(prior_grid),
        'fitted_temperature_and_bias_crossfit': {
            'splits': SPLITS, 'seed': SEED, **average(crossfit),
            'std_of_mean': float(np.std([r['mean'] for r in crossfit]))},
        'metric_maximizing_offsets_crossfit': {
            'splits': ORACLE_SPLITS, **average(oracle), 'std_of_mean': float(np.std([r['mean'] for r in oracle]))},
        'fitted_temperature_and_bias_crossfit_sensitivity': {
            f'{scheme}_penalty{penalty:g}': float(np.mean(values)) for (scheme, penalty), values in sensitivity.items()},
        'metric_maximizing_offsets_in_sample': summary(in_sample),
        'metric_maximizing_offsets_in_sample_other_starts': in_sample_other_starts,
        'squared_loss_readout': summary(scores['squared_loss']),
        'cross_entropy_readout': summary(scores['cross_entropy'])}
    result['auroc_range_other_classes_change'] = {
        'largest_fall': float((area['cross_entropy'] - area['similarity'])[others].min()),
        'largest_rise': float((area['cross_entropy'] - area['similarity'])[others].max())}

    head = np.load(ROOT / 'experiments/joint_versions/primary/e3/joint_all/head-1e-06.npz', allow_pickle=False)
    result['fitted_bias'] = {'correlation_with_log_training_count': float(np.corrcoef(head['bias'], np.log(train))[0, 1]),
                             'six_classes': {words[c]: float(head['bias'][c]) for c in six},
                             'min': float(head['bias'].min()), 'max': float(head['bias'].max())}
    result['per_class'] = [
        {'word': words[c], 'training_events': int(train[c]), 'test_events': int((labels == c).sum()),
         'top10_similarity': float(per_class_hit['similarity'][c]),
         'top10_cross_entropy': float(per_class_hit['cross_entropy'][c]),
         'auroc_similarity': float(area['similarity'][c]), 'auroc_cross_entropy': float(area['cross_entropy'][c])}
        for c in order]
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'per_class'}, indent=1))


if __name__ == '__main__':
    main()
