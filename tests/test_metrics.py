"""Metric unit tests and replays of archived per-event TEST scores."""
import json
from pathlib import Path

import numpy as np
import pytest

from meg2text import metrics, results

ROOT = Path(__file__).resolve().parents[1]

# Archived per-event TEST scores of joint variants and their registry keys.
ARCHIVED_SCORES = {
    "e2": "experiments/test_completion/joint_e2/test-scores.npz",
    "e3": "experiments/joint_versions/primary/e3/joint_all/test-scores.npz",
    "e6": "experiments/joint_e6/v3/test-scores.npz",
    "e8": "experiments/joint_versions/e8/joint_all/test-scores.npz",
    "e9": "experiments/joint_e9/v3/test-scores.npz",
    "e11": "experiments/joint_e11/v1/test-scores.npz",
}


def test_topk_hits_counts_only_strictly_better_candidates():
    scores = np.array([[0.9, 0.5, 0.1], [0.2, 0.2, 0.7], [0.1, 0.8, 0.3]])
    labels = np.array([0, 0, 2])
    assert metrics.topk_hits(scores, labels, k=1).tolist() == [True, False, False]
    assert metrics.topk_hits(scores, labels, k=2).tolist() == [True, True, True]


def test_top1_ties_match_simpleb2t_argmax():
    scores = np.zeros((50, 50))
    labels = np.arange(50)
    assert metrics.topk_hits(scores, labels, k=1).tolist() == (scores.argmax(axis=1) == labels).tolist()
    assert metrics.balanced_topk_accuracy(scores, labels, k=1) == pytest.approx(0.02)
    # Historical Top-10 credits boundary ties, including a completely tied row.
    assert metrics.balanced_topk_accuracy(scores, labels, k=10) == 1.0
    partial_ties = np.array([[0.0, 2.0, 2.0], [1.0, 0.0, 1.0]])
    assert metrics.topk_hits(partial_ties, np.array([2, 0]), k=1).tolist() == [False, True]


def test_topk_hits_rejects_bad_input():
    with pytest.raises(ValueError):
        metrics.topk_hits(np.zeros((2, 3)), np.zeros(2, dtype=int), k=4)
    with pytest.raises(ValueError):
        metrics.topk_hits(np.array([[np.nan, 0.0]]), np.array([0]), k=1)
    with pytest.raises(ValueError):
        metrics.topk_hits(np.zeros((2, 3)), np.zeros(3, dtype=int), k=1)


def test_balanced_accuracy_weights_classes_not_events():
    # Class 0: 9 events, all hit. Class 1: 1 event, missed.
    scores = np.array([[1.0, 0.0]] * 10)
    labels = np.array([0] * 9 + [1])
    assert metrics.balanced_topk_accuracy(scores, labels, k=1) == pytest.approx(0.5)
    assert metrics.topk_hits(scores, labels, k=1).mean() == pytest.approx(0.9)


def test_corpus_mean_is_equal_weight_and_strict():
    values = dict(zip(metrics.CORPORA, (0.492, 0.431, 0.501, 0.464), strict=True))
    assert metrics.corpus_mean(values) == pytest.approx(0.472, abs=1e-15)
    with pytest.raises(ValueError):
        metrics.corpus_mean({"Sherlock1": 0.5})
    with pytest.raises(ValueError):
        metrics.corpus_mean(dict(values, TIMIT=1.2))


@pytest.mark.parametrize("key", sorted(ARCHIVED_SCORES))
def test_archived_scores_reproduce_reported_results(key):
    """Scoring the saved per-event scores gives the registered TEST numbers."""
    expected = results.load_summary()["joint"][key]
    with np.load(ROOT / ARCHIVED_SCORES[key], allow_pickle=False) as data:
        words = data["candidate_words"].astype(str).tolist()
        labels = np.asarray([words.index(w) for w in data["target_word"].astype(str)])
        scores, corpora = data["class_scores"], data["task"].astype(str)
    assert scores.shape == (3172, 50) and len(set(labels.tolist())) == 50
    got = metrics.four_corpus_score(scores, labels, corpora, k=10)
    for corpus, value in expected["per_corpus_top10_balanced_accuracy"].items():
        assert got["per_corpus"][corpus] == pytest.approx(value, abs=1e-12)
    assert got["four_corpus_mean"] == pytest.approx(expected["four_corpus_mean"], abs=1e-12)
    pooled = metrics.balanced_topk_accuracy(scores, labels, k=10)
    assert pooled == pytest.approx(expected["historical_pooled_top10_balanced_accuracy"], abs=1e-12)


def test_archived_e3_result_file_agrees_with_replay():
    result = json.loads((ROOT / "experiments/joint_versions/primary/e3/joint_all/test-result.json").read_text())
    assert result["status"] == "TEST_COMPLETE"
    assert metrics.corpus_mean(result["metrics"]["per_task_macro_top10"]) == pytest.approx(0.6397751471, abs=1e-10)
