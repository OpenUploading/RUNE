"""E8 RBF Nystroem features followed by the E2 ridge solver."""
import numpy as np
from sklearn.kernel_approximation import Nystroem

def fit_mapping(train_features, multiplier):
    rng = np.random.default_rng(4245)
    pairs = rng.integers(0, len(train_features), size=(4096, 2))
    equal = pairs[:, 0] == pairs[:, 1]
    pairs[equal, 1] = (pairs[equal, 1] + 1) % len(train_features)
    a, b = pairs.T
    median = np.median(((train_features[a] - train_features[b]) ** 2).sum(1))
    if not median > 0:
        raise ValueError('Degenerate training distances')
    mapping = Nystroem(kernel='rbf', gamma=multiplier / median,
                       n_components=1024, random_state=4244, n_jobs=1)
    return mapping, mapping.fit_transform(train_features)
