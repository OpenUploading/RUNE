"""Reference implementation of the supervised readouts.

``BalancedLinearReadout`` is the E3 readout: a 50-way linear classifier on
L2-normalised, frozen MEG-XL word features, fitted with class-balanced
cross-entropy and a small L2 penalty on the weights::

    z_i = x_i W + b
    L   = - sum_i a_i log softmax(z_i)[y_i] / sum_i a_i + (lambda / 2) ||W||^2
    a_i = 1 / n_{y_i}            (inverse TRAIN count of the event's class)

The archived experiment minimised this objective with full-batch float64 L-BFGS
in PyTorch; `reproduction/train_readout.py` provides the portable NumPy/SciPy
solver. The objective is convex, the archived selected head ships with the
repository, and it can be loaded with :meth:`BalancedLinearReadout.load`.

``fuse_scores`` is the E14/E15 fusion rule: centre the frozen-T5 candidate
log-probabilities per event, scale them by ``alpha`` (fitted on TRAIN only) and
add them to the E3 scores.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .resources import DATA_ROOT, E3_HEAD

#: The selected E3 head of the joint run (lambda = 1e-6), tracked in Git.
ARCHIVED_E3_HEAD = DATA_ROOT / E3_HEAD


def l2_normalize(features):
    """Scale every row to unit Euclidean norm (the E3 input normalisation)."""
    import numpy as np

    features = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not (norms > 0).all():
        raise ValueError("cannot normalise an all-zero feature row")
    return features / norms


def balanced_objective(weights, bias, features, labels, class_weights, l2):
    """Class-balanced cross-entropy with an L2 penalty; returns loss and gradients.

    ``class_weights[c]`` is the per-event weight of class ``c`` (``1 / n_c`` for
    E3). The data term is the weighted mean, as in
    ``torch.nn.functional.cross_entropy(..., weight=class_weights)``.
    """
    import numpy as np

    logits = features @ weights + bias
    logits -= logits.max(axis=1, keepdims=True)
    log_norm = np.log(np.exp(logits).sum(axis=1, keepdims=True))
    log_prob = logits - log_norm
    event_weights = class_weights[labels]
    event_weights = event_weights / event_weights.sum()
    rows = np.arange(len(labels))
    loss = -(event_weights * log_prob[rows, labels]).sum() + 0.5 * l2 * np.square(weights).sum()
    delta = np.exp(log_prob)
    delta[rows, labels] -= 1.0
    delta *= event_weights[:, None]
    return float(loss), features.T @ delta + l2 * weights, delta.sum(axis=0)


@dataclass
class BalancedLinearReadout:
    """E3: class-balanced linear classifier on frozen, L2-normalised features."""

    l2: float = 1e-6
    max_iter: int = 2000
    tolerance: float = 1e-8
    coefficients: object = field(default=None, repr=False)
    bias: object = field(default=None, repr=False)
    candidate_words: object = field(default=None, repr=False)
    optimization: dict = field(default_factory=dict, repr=False)

    def fit(self, features, labels, n_classes: int | None = None):
        """Fit from zero-initialised weights; ``features`` are normalised here."""
        import numpy as np
        from scipy.optimize import minimize

        x = l2_normalize(features)
        y = np.asarray(labels, dtype=np.int64)
        n_classes = int(y.max()) + 1 if n_classes is None else n_classes
        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        if (counts == 0).any():
            raise ValueError("every class needs at least one training event")
        class_weights = 1.0 / counts
        dim = x.shape[1]

        def flat_objective(theta):
            w = theta[: dim * n_classes].reshape(dim, n_classes)
            loss, grad_w, grad_b = balanced_objective(w, theta[dim * n_classes:], x, y, class_weights, self.l2)
            return loss, np.concatenate([grad_w.ravel(), grad_b])

        result = minimize(
            flat_objective,
            np.zeros(dim * n_classes + n_classes),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "gtol": self.tolerance, "ftol": 0.0, "maxcor": 40},
        )
        self.coefficients = result.x[: dim * n_classes].reshape(dim, n_classes)
        self.bias = result.x[dim * n_classes:]
        self.optimization = {
            "objective": float(result.fun),
            "max_abs_gradient": float(np.abs(result.jac).max()),
            "iterations": int(result.nit),
            "converged": bool(result.success),
        }
        return self

    def decision_function(self, features):
        """Class scores ``normalize(x) @ W + b`` of shape ``(n_events, n_classes)``."""
        if self.coefficients is None:
            raise RuntimeError("the readout has not been fitted or loaded")
        return l2_normalize(features) @ self.coefficients + self.bias

    def save(self, path) -> None:
        import numpy as np

        arrays = {"coefficients": self.coefficients, "bias": self.bias}
        if self.candidate_words is not None:
            arrays["candidate_words"] = np.asarray(self.candidate_words)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path=ARCHIVED_E3_HEAD, l2: float = 1e-6) -> BalancedLinearReadout:
        """Load a saved head; defaults to the archived, selected joint E3 head."""
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            words = data["candidate_words"].astype(str).tolist() if "candidate_words" in data.files else None
            return cls(l2=l2, coefficients=data["coefficients"], bias=data["bias"], candidate_words=words)


def fuse_scores(base_scores, branch_log_probs, alpha: float):
    """E14/E15 fusion: ``base + alpha * (branch - mean_over_candidates(branch))``."""
    import numpy as np

    base = np.asarray(base_scores, dtype=np.float64)
    branch = np.asarray(branch_log_probs, dtype=np.float64)
    if base.shape != branch.shape:
        raise ValueError("base and branch scores must have the same shape")
    return base + alpha * (branch - branch.mean(axis=1, keepdims=True))
