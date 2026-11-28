"""Fit one nonnegative coefficient on frozen TRAIN scores, without VAL access."""
import numpy as np

LOSS_TOL = 1e-8
INTERVAL_RTOL = 1e-10

class TrainFusionObjective:
    def __init__(self, base, phone, labels, *, split, batch_size=8192):
        if split != 'TRAIN':
            raise ValueError('Fusion fitting accepts TRAIN only')
        if base.ndim != 2 or base.shape != phone.shape or base.shape[0] == 0 or base.shape[1] < 2:
            raise ValueError('Expected matching nonempty score matrices')
        if labels.shape != (len(base),) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError('Expected integer labels')
        if np.any(labels < 0) or np.any(labels >= base.shape[1]):
            raise ValueError('Invalid label')
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError('Invalid batch size')
        self.base, self.phone, self.labels = base, phone, labels
        self.batch_size = batch_size
        counts = np.bincount(labels.astype(np.int64), minlength=base.shape[1])
        if np.any(counts == 0):
            raise ValueError('Every candidate needs a positive TRAIN count')
        self.class_weights = len(base) / (len(counts) * counts.astype(np.float64))
        self.weight_sum = float(np.dot(counts, self.class_weights))
        self.scale = 0.0
        for lo in range(0, len(base), batch_size):
            b = np.asarray(base[lo:lo+batch_size], dtype=np.float64)
            a = np.asarray(phone[lo:lo+batch_size], dtype=np.float64)
            if not np.isfinite(b).all() or not np.isfinite(a).all():
                raise ValueError('Nonfinite score cache')
            with np.errstate(over='raise', invalid='raise'):
                shifted = a - a.max(1, keepdims=True)
                centered = shifted - shifted.mean(1, keepdims=True)
                block_scale = float(np.abs(centered).max())
            if not np.isfinite(block_scale):
                raise FloatingPointError('Nonfinite score scale in cache block')
            self.scale = max(self.scale, block_scale)
        if not np.isfinite(self.scale):
            raise FloatingPointError('Nonfinite score scale')
        self.evaluations = 0

    def batches(self):
        for lo in range(0, len(self.labels), self.batch_size):
            y = self.labels[lo:lo+self.batch_size]
            ix = np.arange(len(y))
            b = np.asarray(self.base[lo:lo+self.batch_size], dtype=np.float64)
            a = np.asarray(self.phone[lo:lo+self.batch_size], dtype=np.float64)
            b = b - b[ix, y, None]
            q = (a - a[ix, y, None]) / self.scale if self.scale else np.zeros_like(a)
            yield b, q, self.class_weights[y]

    def evaluate(self, beta, *, limit_gap=False):
        if not np.isfinite(beta) or beta < 0:
            raise ValueError('Invalid nonnegative coefficient')
        loss = gradient = gap = 0.0
        for b, q, weights in self.batches():
            z = b + beta * q
            if not np.isfinite(z).all():
                raise FloatingPointError('Score arithmetic overflow')
            peak = z.max(1)
            ex = np.exp(z - peak[:, None])
            normalizer = ex.sum(1)
            loss += float(np.dot(weights, peak + np.log(normalizer)))
            gradient += float(np.dot(weights, (ex*q).sum(1)/normalizer))
            if limit_gap:
                if np.any(q > 0):
                    raise ValueError('Limit gap only exists when every true class maximizes phone score')
                tied = q == 0
                inside = np.where(tied, b, -np.inf)
                im = inside.max(1)
                ilog = im + np.log(np.exp(inside-im[:, None]).sum(1))
                outside = np.where(tied, -np.inf, z)
                om = outside.max(1)
                safe_om = np.where(np.isfinite(om), om, 0)
                osum = np.exp(outside-safe_om[:, None]).sum(1)
                olog = np.full_like(osum, -np.inf)
                present = osum > 0
                olog[present] = safe_om[present] + np.log(osum[present])
                gap += float(np.dot(weights, np.logaddexp(0, olog-ilog)))
        self.evaluations += 1
        result = {'loss': loss/self.weight_sum, 'gradient': gradient/self.weight_sum}
        if limit_gap:
            result['limit_gap'] = gap/self.weight_sum
        if not all(np.isfinite(v) for v in result.values()):
            raise FloatingPointError('Nonfinite fusion objective')
        return result

    def gradient_at_infinity(self):
        return sum(float(np.dot(w, q.max(1))) for _, q, w in self.batches()) / self.weight_sum

def fit_train_alpha(base, phone, labels, *, split, batch_size=8192):
    objective = TrainFusionObjective(base, phone, labels, split=split, batch_size=batch_size)
    initial = objective.evaluate(0)
    if objective.scale == 0 or initial['gradient'] >= 0:
        return dict(status='PASS', mode='zero_boundary', alpha=0., beta=0., scale=objective.scale,
                    initial=initial, final=initial, bracket=[0., 0.], evaluations=objective.evaluations)
    g_inf = objective.gradient_at_infinity()
    if g_inf < 0 or not np.isfinite(g_inf):
        raise FloatingPointError('Invalid asymptotic derivative')
    infinite = g_inf == 0
    def ev(beta):
        return objective.evaluate(beta, limit_gap=infinite)
    def reached(record):
        return record['limit_gap'] <= LOSS_TOL if infinite else record['gradient'] >= 0
    low, high = 0., 1.
    if infinite:
        at_zero = ev(0.)
        if reached(at_zero):
            return dict(status='PASS', mode='epsilon_infimum', alpha=0., beta=0., scale=objective.scale,
                        initial=initial, final=at_zero, bracket=[0., 0.], evaluations=objective.evaluations)
    upper = ev(high)
    while not reached(upper):
        low, high = high, high*2
        if not np.isfinite(high):
            raise FloatingPointError('Unrepresentable fusion bracket')
        upper = ev(high)
    while True:
        width = high-low
        precision = width <= INTERVAL_RTOL * max(1., high)
        bound = upper['limit_gap'] if infinite else upper['gradient']*width
        if precision and bound <= LOSS_TOL:
            break
        middle = low+width/2
        if middle == low or middle == high:
            raise FloatingPointError('Fusion bracket stagnated before required accuracy')
        record = ev(middle)
        if reached(record):
            high, upper = middle, record
        else:
            low = middle
    alpha = high/objective.scale
    if not np.isfinite(alpha) or upper['loss'] > initial['loss']+LOSS_TOL:
        raise FloatingPointError('Invalid fitted fusion result')
    return dict(status='PASS', mode='epsilon_infimum' if infinite else 'finite_minimum',
                alpha=alpha, beta=high, scale=objective.scale, initial=initial, final=upper,
                gradient_at_infinity=g_inf, bracket=[low, high],
                loss_gap_bound=bound, evaluations=objective.evaluations)
