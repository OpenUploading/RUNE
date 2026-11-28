"""Class-balanced ridge, used for E2 and intermediate-layer E7."""
import torch

def fit(x, labels, num_classes, scale):
    """Weighted ridge with a free intercept and equal total weight per class."""
    x = torch.nn.functional.normalize(x.double(), dim=1)
    counts = torch.bincount(labels, minlength=num_classes).double()
    if (counts <= 0).any():
        raise ValueError('Training must cover every candidate class')
    weights = counts[labels].reciprocal()
    weight_sum = weights.sum()
    targets = torch.nn.functional.one_hot(labels, num_classes).double()
    x_mean = (x * weights[:, None]).sum(0) / weight_sum
    y_mean = (targets * weights[:, None]).sum(0) / weight_sum
    centered_x, centered_y = x - x_mean, targets - y_mean
    gram = centered_x.T @ (weights[:, None] * centered_x)
    ridge = float(scale * torch.trace(gram) / x.shape[1])
    if not ridge > 0:
        raise ValueError('Degenerate training features')
    coefficients = torch.linalg.solve(gram + ridge * torch.eye(x.shape[1], dtype=torch.float64),
                                       centered_x.T @ (weights[:, None] * centered_y))
    return dict(coefficients=coefficients, x_mean=x_mean, y_mean=y_mean, ridge=ridge)

def score(model, x):
    return (torch.nn.functional.normalize(x.double(), dim=1) - model['x_mean']) @ model['coefficients'] + model['y_mean']

def balanced_top10(scores, y):
    hits = (scores.topk(10, dim=1).indices == y[:, None]).any(1)
    return float(torch.stack([hits[y == c].double().mean() for c in torch.unique(y)]).mean())
