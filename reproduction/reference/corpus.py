"""E16/E17: fixed E3 logits plus supported corpus bias/private readout."""
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LAMBDA = 1e-6
PHASES = (dict(max_iter=300, max_eval=450, tolerance_grad=1e-7, tolerance_change=1e-10),
          dict(max_iter=1700, max_eval=2550, tolerance_grad=1e-8, tolerance_change=1e-12))


def train_statistics(x, labels, tasks, classes):
    counts = np.bincount(labels, minlength=classes)
    if min(counts) <= 0: raise ValueError('Every fixed candidate needs TRAIN support')
    weights = len(labels) / (classes * counts.astype(np.float64))
    support = np.zeros((4, classes), dtype=bool)
    centers = np.zeros((4, x.shape[1]), dtype=np.float64)
    for c in range(4):
        rows = np.flatnonzero(tasks == c)
        if not len(rows): raise ValueError('Missing TRAIN corpus')
        support[c, np.unique(labels[rows])] = True
        total = 0.; anchor = x[rows[0]]
        for lo in range(0, len(rows), 8192):
            ids = rows[lo:lo+8192]; w = weights[labels[ids]]
            centers[c] += ((x[ids] - anchor) * w[:, None]).sum(0); total += w.sum()
        centers[c] = anchor + centers[c] / total
    if not np.isfinite(centers).all(): raise ValueError('Nonfinite TRAIN center')
    return centers, support, weights


class Readout(nn.Module):
    def __init__(self, arm, dimension, support):
        super().__init__()
        if arm not in ('bias', 'private'): raise ValueError('Unknown arm')
        self.arm = arm
        self.register_buffer('support', torch.as_tensor(support, dtype=torch.bool))
        self.bias = nn.Parameter(torch.zeros(support.shape, dtype=torch.float64))
        self.raw_weights = nn.Parameter(torch.zeros(4, dimension, support.shape[1], dtype=torch.float64)) if arm == 'private' else None

    def effective(self):
        if self.raw_weights is None: return None
        mask = self.support[:, None, :]
        active = self.raw_weights * mask
        mean = active.sum(0, keepdim=True) / mask.sum(0, keepdim=True).clamp_min(1)
        return (active - mean) * mask

    def forward(self, centered, base, corpus, offset=0):
        score = base + self.bias[corpus] * self.support[corpus]
        if self.raw_weights is not None: score = score + centered @ self.effective()[(corpus + offset) % 4]
        return score

    def penalty(self):
        result = (self.bias * self.support).square().sum()
        if self.raw_weights is not None: result = result + self.raw_weights.square().sum()
        return .5 * LAMBDA * result


def device_groups(x, base, labels, tasks, centers, weights, arm, device):
    """Four disjoint allocations; no N x D x K indexed weight expansion."""
    groups = []
    for c in range(4):
        ids = np.flatnonzero(tasks == c)
        if not len(ids): continue
        centered = torch.from_numpy(x[ids] - centers[c]).to(device) if arm == 'private' else None
        groups.append((c, ids, centered, torch.tensor(base[ids], dtype=torch.float64, device=device),
                       torch.tensor(labels[ids], dtype=torch.long, device=device),
                       torch.tensor(weights[labels[ids]], dtype=torch.float64, device=device)))
    return groups


def objective_gradient(model, groups, count):
    model.zero_grad(set_to_none=True)
    total = 0.
    for c, _, x, base, y, w in groups:
        loss = (F.cross_entropy(model(x, base, c), y, reduction='none') * w).sum() / count
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite objective')
        loss.backward(); total += float(loss.detach())
    penalty = model.penalty(); penalty.backward(); total += float(penalty.detach())
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError('Missing/nonfinite parameter gradient')
    gradient = max(float(p.grad.abs().max()) for p in model.parameters())
    return total, gradient


def fit(model, groups, count, guard=lambda: None, report=lambda _: None, phases=PHASES):
    """Exactly one LBFGS object, with the original two convergence phases."""
    started = time.monotonic(); calls = 0
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1., history_size=40, line_search_fn='strong_wolfe', **phases[0])
    first = next(model.parameters()); history = []
    def closure():
        nonlocal calls
        if calls % 20 == 0: guard()
        loss, _ = objective_gradient(model, groups, count); calls += 1
        return torch.tensor(loss, dtype=torch.float64, device=first.device)
    initial = float(closure())
    for index, options in enumerate(phases):
        optimizer.param_groups[0].update(options)
        optimizer.step(closure)
        loss, gradient = objective_gradient(model, groups, count); calls += 1
        state = optimizer.state[first]
        row = dict(phase=index+1, objective=loss, max_abs_gradient=gradient, iterations=state.get('n_iter', 0),
                   optimizer_evaluations=state.get('func_evals', 0), closure_calls=calls,
                   elapsed_seconds=time.monotonic()-started, options=options)
        history.append(row); report(row)
        if gradient <= 1e-6: break
    finite = all(torch.isfinite(p).all().item() for p in model.parameters())
    converged = finite and loss <= initial and gradient <= 1e-6
    return dict(status='CONVERGED' if converged else 'INCOMPLETE', initial_objective=initial, final_objective=loss,
                max_abs_gradient=gradient, finite=finite, closure_calls=calls, iterations=state.get('n_iter', 0),
                elapsed_seconds=time.monotonic()-started, phases=history, optimizer_instances=1)


def head_arrays(model, centers, words, global_indices):
    return dict(arm=np.asarray(model.arm), raw_weights=model.raw_weights.detach().cpu().numpy() if model.raw_weights is not None else np.empty((0,), dtype=np.float64),
                bias=model.bias.detach().cpu().numpy(), centers=np.asarray(centers, dtype=np.float64),
                support=model.support.cpu().numpy(), candidate_words=np.asarray(words), candidate_global_indices=np.asarray(global_indices, dtype=np.int64))


def load_head(path):
    with np.load(path, allow_pickle=False) as z: head = {k: z[k].copy() for k in z.files}
    validate_head(head); return head


def validate_head(head):
    keys = {'arm', 'raw_weights', 'bias', 'centers', 'support', 'candidate_words', 'candidate_global_indices'}
    if set(head) != keys: raise ValueError('Head schema differs')
    c, k = head['support'].shape; d = head['centers'].shape[1]; arm = str(head['arm'])
    if c != 4 or head['support'].dtype != bool or head['bias'].shape != (4,k) or head['centers'].shape != (4,d): raise ValueError('Head dimensions differ')
    if len(head['candidate_words']) != k or head['candidate_global_indices'].shape != (k,) or len(set(head['candidate_words'].tolist())) != k: raise ValueError('Candidates differ')
    if arm not in ('bias','private') or head['raw_weights'].shape != ((4,d,k) if arm == 'private' else (0,)): raise ValueError('Arm schema differs')
    for name in ('raw_weights','bias','centers'):
        if head[name].dtype != np.float64 or not np.isfinite(head[name]).all(): raise ValueError('Invalid head precision/value')
    if np.any(head['bias'][~head['support']] != 0): raise ValueError('Inactive bias is nonzero')


def effective_numpy(head):
    if str(head['arm']) == 'bias': return None
    mask = head['support'][:, None, :]; active = head['raw_weights'] * mask
    return (active - active.sum(0, keepdims=True) / np.maximum(mask.sum(0, keepdims=True), 1)) * mask


def score_numpy(head, x, base, tasks, offset=0):
    """x is uncentered target FP64 (stored normalized FP32 / 32)."""
    validate_head(head)
    if offset not in (0,1,2,3) or x.dtype != np.float64 or base.dtype != np.float64: raise ValueError('Scoring precision/offset differs')
    if x.shape != (len(base), head['centers'].shape[1]) or base.shape[1] != head['bias'].shape[1] or tasks.shape != (len(base),) or not np.isin(tasks,[0,1,2,3]).all(): raise ValueError('Scoring shapes differ')
    out = base.copy(); effective = effective_numpy(head)
    for c in range(4):
        ids = np.flatnonzero(tasks == c)
        out[ids] += head['bias'][c] * head['support'][c]
        if effective is not None: out[ids] += (x[ids] - head['centers'][c]) @ effective[(c + offset) % 4]
    if not np.isfinite(out).all(): raise ValueError('Nonfinite scores')
    return out


@torch.no_grad()
def score_torch(model, x, base, tasks, centers, device, offset=0):
    out = np.empty_like(base)
    for c in range(4):
        ids = np.flatnonzero(tasks == c)
        for lo in range(0, len(ids), 4096):
            rows = ids[lo:lo+4096]
            xx = torch.tensor(x[rows]-centers[c], dtype=torch.float64, device=device) if model.arm == 'private' else None
            bb = torch.tensor(base[rows], dtype=torch.float64, device=device)
            out[rows] = model(xx, bb, c, offset).cpu().numpy()
    return out


def metrics(scores, labels, tasks):
    top = torch.from_numpy(np.asarray(scores)).topk(min(10,scores.shape[1]), dim=1).indices.numpy()
    hit = np.any(top == labels[:,None], axis=1); result = {}
    for c, name in enumerate(('Sherlock','TIMIT','MOCHATIMIT','TheMoth')):
        rows = tasks == c; present = np.unique(labels[rows])
        if not len(present): raise ValueError('Missing metric corpus')
        result[name] = float(np.mean([hit[rows & (labels == k)].mean() for k in present]))
    return dict(by_corpus=result, corpus_mean_top10=float(np.mean(list(result.values()))))


def replay(reference, actual, labels, tasks):
    if not np.isfinite(reference).all() or not np.isfinite(actual).all(): raise RuntimeError('Nonfinite replay scores')
    error = float(np.abs(reference-actual).max())
    def top(a): return np.sort(torch.from_numpy(a).topk(min(10,a.shape[1]), dim=1).indices.numpy(), axis=1)
    exact = np.array_equal(top(reference),top(actual)); metric_exact = metrics(reference,labels,tasks) == metrics(actual,labels,tasks)
    if error > 1e-9 or not exact or not metric_exact: raise RuntimeError('Saved CPU/GPU replay failed')
    return dict(max_abs=error, top10_membership_exact=exact, corpus_metrics_exact=metric_exact, bitwise_scores_claimed=False)
