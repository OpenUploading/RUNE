"""Reference readout: objective, optimiser, archived head and score fusion."""
import numpy as np
import pytest

from meg2text import metrics, readout


def _toy(seed=0, n=600, dim=12, classes=5):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(classes, dim)) * 3
    # Imbalanced on purpose: class c has (c + 1) shares of the events.
    labels = rng.choice(classes, size=n, p=np.arange(1, classes + 1) / np.arange(1, classes + 1).sum())
    return centres[labels] + rng.normal(size=(n, dim)), labels


def test_objective_matches_independent_formula_and_finite_differences():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(17, 7))
    y = np.array([0] * 10 + [1] * 5 + [2] * 2)
    w, b = rng.normal(size=(7, 3)), rng.normal(size=3)
    cw = 1 / np.bincount(y)
    loss, grad_w, grad_b = readout.balanced_objective(w, b, x, y, cw, 1e-4)

    logits = x @ w + b
    prob = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    a = cw[y] / cw[y].sum()
    assert loss == pytest.approx(-(a * np.log(prob[np.arange(17), y])).sum() + 0.5e-4 * (w ** 2).sum(), abs=1e-12)

    eps = 1e-6
    for index in [(0, 0), (3, 1), (6, 2)]:
        step = np.zeros_like(w)
        step[index] = eps
        numeric = (readout.balanced_objective(w + step, b, x, y, cw, 1e-4)[0]
                   - readout.balanced_objective(w - step, b, x, y, cw, 1e-4)[0]) / (2 * eps)
        assert grad_w[index] == pytest.approx(numeric, abs=1e-7)
    step = np.array([0.0, eps, 0.0])
    numeric = (readout.balanced_objective(w, b + step, x, y, cw, 1e-4)[0]
               - readout.balanced_objective(w, b - step, x, y, cw, 1e-4)[0]) / (2 * eps)
    assert grad_b[1] == pytest.approx(numeric, abs=1e-7)


def test_each_class_contributes_equally_to_the_loss():
    """Duplicating all events of one class must not move the objective."""
    x, y = _toy(n=200)
    x = readout.l2_normalize(x)
    rng = np.random.default_rng(1)
    w, b = rng.normal(size=(x.shape[1], 5)), rng.normal(size=5)
    base = readout.balanced_objective(w, b, x, y, 1 / np.bincount(y, minlength=5), 1e-6)[0]
    extra = y == 2
    x2, y2 = np.concatenate([x, x[extra]]), np.concatenate([y, y[extra]])
    doubled = readout.balanced_objective(w, b, x2, y2, 1 / np.bincount(y2, minlength=5), 1e-6)[0]
    assert doubled == pytest.approx(base, abs=1e-12)


def test_fit_converges_and_separates_toy_classes():
    x, y = _toy()
    model = readout.BalancedLinearReadout(l2=1e-6).fit(x, y, n_classes=5)
    assert model.optimization["max_abs_gradient"] < 1e-5
    scores = model.decision_function(x)
    assert scores.shape == (600, 5)
    assert metrics.balanced_topk_accuracy(scores, y, k=1) > 0.95


def test_fit_requires_every_class():
    x, y = _toy()
    with pytest.raises(ValueError):
        readout.BalancedLinearReadout().fit(x, y, n_classes=6)


def test_save_and_load_round_trip(tmp_path):
    x, y = _toy(n=120)
    model = readout.BalancedLinearReadout(max_iter=50).fit(x, y, n_classes=5)
    model.candidate_words = ["a", "b", "c", "d", "e"]
    model.save(tmp_path / "head.npz")
    loaded = readout.BalancedLinearReadout.load(tmp_path / "head.npz")
    assert loaded.candidate_words == model.candidate_words
    assert np.array_equal(loaded.decision_function(x), model.decision_function(x))


def test_archived_e3_head_loads():
    head = readout.BalancedLinearReadout.load()
    assert head.coefficients.shape == (1024, 50) and head.bias.shape == (50,)
    assert len(set(head.candidate_words)) == 50
    assert np.isfinite(head.coefficients).all() and np.isfinite(head.bias).all()
    scores = head.decision_function(np.random.default_rng(0).normal(size=(4, 1024)))
    assert scores.shape == (4, 50)


def test_fusion_rule():
    rng = np.random.default_rng(3)
    base, branch = rng.normal(size=(6, 50)), rng.normal(size=(6, 50))
    assert np.array_equal(readout.fuse_scores(base, branch, 0.0), base)
    fused = readout.fuse_scores(base, branch, 0.0673861)
    # A per-event constant added to the branch cannot change the fused scores.
    shifted = readout.fuse_scores(base, branch + rng.normal(size=(6, 1)), 0.0673861)
    assert np.allclose(fused, shifted, atol=1e-12)
    assert np.allclose((fused - base).mean(axis=1), 0, atol=1e-12)
    with pytest.raises(ValueError):
        readout.fuse_scores(base, branch[:, :10], 0.1)
