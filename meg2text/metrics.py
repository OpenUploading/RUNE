"""Benchmark metric: Top-k balanced accuracy per corpus and its four-corpus mean.

Definitions (they match the archived evaluation code exactly):

* Top-1 uses a single ``argmax`` prediction, breaking ties at the first candidate
  index, as in SimpleB2T. For k > 1, boundary ties count in favour of the true
  class, preserving the archived MEG-XL Top-10 evaluation rule.
* *Balanced accuracy* is the unweighted mean of the per-class hit rates over the
  classes that actually occur in the evaluated rows.
* The headline score is the arithmetic mean of the balanced accuracies of the
  four LibriBrain100 corpora, so every corpus weighs 25% regardless of its size.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence

#: Canonical corpus keys, in reporting order, and their display names.
CORPORA: tuple[str, ...] = ("Sherlock1", "TIMIT", "MOCHATIMIT", "TheMoth")
CORPUS_NAMES: Mapping[str, str] = {
    "Sherlock1": "Sherlock",
    "TIMIT": "TIMIT",
    "MOCHATIMIT": "MOCHA-TIMIT",
    "TheMoth": "TheMoth",
}


def topk_hits(scores, labels, k: int = 10):
    """Return a boolean array: is the true class within the top ``k`` scores?

    Parameters
    ----------
    scores : array of shape ``(n_events, n_classes)``
        Higher means more likely.
    labels : integer array of shape ``(n_events,)``
        Index of the true class of each event.
    k : int
        Number of candidates that count as a hit (10 for the Top-10 protocol,
        1 for the SimpleB2T single-observation protocol).
        Top-1 ties use the first candidate index; k > 1 retains boundary ties.
    """
    import numpy as np

    scores = np.asarray(scores)
    labels = np.asarray(labels)
    if scores.ndim != 2 or labels.shape != (scores.shape[0],):
        raise ValueError("scores must be (n_events, n_classes) and labels (n_events,)")
    if not 1 <= k <= scores.shape[1]:
        raise ValueError(f"k={k} is outside 1..{scores.shape[1]}")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain non-finite values")
    if k == 1:
        return scores.argmax(axis=1) == labels
    true_score = scores[np.arange(len(labels)), labels]
    # Number of candidates that strictly beat the true class.
    better = (scores > true_score[:, None]).sum(axis=1)
    return better < k


def balanced_topk_accuracy(scores, labels, k: int = 10) -> float:
    """Top-``k`` accuracy averaged over the classes present in ``labels``."""
    import numpy as np

    labels = np.asarray(labels)
    if labels.size == 0:
        raise ValueError("cannot score an empty set of events")
    hits = topk_hits(scores, labels, k)
    return float(np.mean([hits[labels == c].mean() for c in np.unique(labels)]))


def per_corpus_balanced_accuracy(scores, labels, corpora: Sequence[Hashable], k: int = 10) -> dict:
    """Balanced Top-``k`` accuracy computed separately inside each corpus."""
    import numpy as np

    scores = np.asarray(scores)
    labels = np.asarray(labels)
    corpora = np.asarray(corpora)
    if corpora.shape != labels.shape:
        raise ValueError("corpora must have one entry per event")
    return {
        str(name): balanced_topk_accuracy(scores[corpora == name], labels[corpora == name], k)
        for name in sorted(set(corpora.tolist()))
    }


def corpus_mean(per_corpus: Mapping[str, float], corpora: Iterable[str] = CORPORA) -> float:
    """Equal-weight mean over ``corpora``; raises unless exactly those are given."""
    corpora = tuple(corpora)
    if set(per_corpus) != set(corpora):
        raise ValueError(f"expected exactly the corpora {corpora}, got {sorted(per_corpus)}")
    values = [float(per_corpus[c]) for c in corpora]
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in values):
        raise ValueError("corpus accuracies must be finite fractions in [0, 1]")
    return math.fsum(values) / len(values)


def four_corpus_score(scores, labels, corpora: Sequence[Hashable], k: int = 10) -> dict:
    """Headline metric: per-corpus balanced Top-``k`` accuracy and its mean."""
    per_corpus = per_corpus_balanced_accuracy(scores, labels, corpora, k)
    return {"per_corpus": per_corpus, "four_corpus_mean": corpus_mean(per_corpus)}
