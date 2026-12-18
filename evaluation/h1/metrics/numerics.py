"""Pure numerical metrics. Testable without any neural model."""
import itertools
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata


def finite(a):
    a = np.asarray(a, dtype=np.float64)
    if not a.size or not np.isfinite(a).all():
        raise ValueError('Empty or nonfinite model output')
    return a


def unit(a):
    a = finite(a)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if (n <= 1e-12).any():
        raise ValueError('Zero embedding')
    return a / n


def frechet(reference, generated):
    """Unbiased sample covariance (ddof=1), symmetric PSD square root, no ridge.

    Features are ALL time patches, not per-clip means. Resampling is by group
    at the caller, never by independent time patches.
    """
    a, b = finite(reference), finite(generated)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or min(len(a), len(b)) < 2:
        raise ValueError('FAD needs two aligned feature spaces and >=2 observations')
    ca, cb = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    eigen, vectors = np.linalg.eigh(ca)
    root = (vectors * np.sqrt(np.maximum(eigen, 0))) @ vectors.T
    product = root @ cb @ root
    cross = np.sqrt(np.maximum(np.linalg.eigvalsh((product + product.T) / 2), 0)).sum()
    value = np.sum((a.mean(0) - b.mean(0)) ** 2) + np.trace(ca + cb) - 2 * cross
    if value < -1e-6 * max(1., np.trace(ca + cb)):
        raise ValueError('Numerically invalid FAD')
    return float(max(value, 0))


def softmax(logits):
    x = finite(logits)
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


def musicgen_kl(reference_probs, generated_probs, epsilon=1e-6):
    """AudioCraft convention sum p_ref * (log p_ref - log(p_gen+eps)).

    The small epsilon bias (including slightly negative identical scores) is
    retained, not silently clamped. This is a Softmax comparison surrogate,
    NOT a calibrated exclusive AudioSet classifier probability model.
    """
    p, q = finite(reference_probs), finite(generated_probs)
    if p.shape != q.shape or (p < 0).any() or (q < 0).any():
        raise ValueError('KL distributions mismatch')
    if not np.allclose(p.sum(-1), 1) or not np.allclose(q.sum(-1), 1):
        raise ValueError('KL expects documented normalized Softmax vectors')
    return float(np.sum(np.where(p > 0, p * (np.log(np.maximum(p, 1e-300)) - np.log(q + epsilon)), 0)))


def va_metrics(target, prediction):
    t, p = finite(target), finite(prediction)
    if t.shape != (2,) or p.shape != (2,) or (t < 1).any() or (t > 9).any():
        raise ValueError('Target VA must be [valence, arousal] on 1..9')
    d = p - t
    return {'distance': float(np.linalg.norm(d)), 'normalized_distance': float(np.linalg.norm(d) / 8),
            'valence_abs_error': float(abs(d[0])), 'arousal_abs_error': float(abs(d[1])),
            'valence_squared_error': float(d[0] ** 2), 'arousal_squared_error': float(d[1] ** 2),
            'prediction_out_of_range': bool((p < 1).any() or (p > 9).any())}


def correlation(a, b, spearman=False):
    a, b = finite(a), finite(b)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    if spearman:
        a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1])


def classification(scores, positives, threshold=.5, top_k=5):
    """Partial MUSE annotations: unlisted classes are not verified negatives."""
    s = finite(scores)
    if s.ndim != 1 or (s < 0).any() or (s > 1).any():
        raise ValueError('Expected independent Sigmoid scores')
    y = np.zeros(len(s), bool)
    y[list(set(positives))] = True
    pred = s >= threshold
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    supported = bool(y.any())
    return {'supported': supported, 'positive_classes': np.flatnonzero(y).tolist(),
            'predicted_classes': np.flatnonzero(pred).tolist(), 'tp': tp, 'fp': fp, 'fn': fn,
            'predicted_count': int(pred.sum()), 'positive_score': float(s[y].mean()) if supported else None,
            'top1_hit': float(y[np.argmax(s)]) if supported else None,
            'topk_hit': float(y[np.argsort(-s, kind='stable')[:top_k]].any()) if supported else None,
            'precision_proxy': tp / (tp + fp) if supported and tp + fp else (0. if supported else None),
            'recall': tp / (tp + fn) if supported else None,
            'f1_proxy': 2 * tp / (2 * tp + fp + fn) if supported else None}


def retrieval(query, reference, groups, shuffle_seed=20261201):
    q, r = unit(query), unit(reference)
    if q.shape != r.shape or len(groups) != len(q):
        raise ValueError('Retrieval image order mismatch')
    s = q @ r.T
    # Mid-rank prevents an arbitrary ID-order advantage for ties.
    strict = [float(rankdata(-s[i], method='average')[i]) for i in range(len(q))]
    group = [float(1 + np.sum(s[i] > max(s[i, j] for j in range(len(r)) if groups[j] == groups[i]))) for i in range(len(q))]
    rng = np.random.RandomState(shuffle_seed)
    shift = int(rng.randint(1, len(q))) if len(q) > 1 else 0
    shuffled = np.roll(np.arange(len(q)), shift)
    negative = [(float(np.delete(s[i], i).mean()) if len(q) > 1 else None) for i in range(len(q))]
    return {'paired_cosine': np.diag(s).tolist(), 'shuffled_cosine': s[np.arange(len(q)), shuffled].tolist(),
            'negative_mean_cosine': negative, 'strict_rank': strict, 'group_rank': group,
            'strict_recall': {str(k): float(np.mean(np.asarray(strict) <= k)) for k in (1, 5, 10)},
            'group_recall': {str(k): float(np.mean(np.asarray(group) <= k)) for k in (1, 5, 10)},
            'mean_rank': float(np.mean(strict)), 'median_rank': float(np.median(strict)),
            'tie_rule': 'strict mid-rank, group best-positive competition rank', 'gallery_count': len(r)}


def summary(values, groups, repeats=2000, seed=20261201):
    x = finite(values)
    if len(x) != len(groups):
        raise ValueError('Bootstrap grouping mismatch')
    buckets = [np.flatnonzero(np.asarray(groups) == g) for g in sorted(set(groups))]
    rng = np.random.RandomState(seed)
    sums = np.asarray([x[b].sum() for b in buckets])
    counts = np.asarray([len(b) for b in buckets])
    draws = rng.randint(len(buckets), size=(repeats, len(buckets)))
    samples = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {'mean': float(x.mean()), 'median': float(np.median(x)), 'std': float(x.std()),
            'images': len(x), 'annotation_groups': len(buckets), 'ci95_group_bootstrap': np.percentile(samples, [2.5, 97.5]).tolist()}


def paired(records, metric, repeats=2000, seed=20261201):
    """Seeds averaged within image first; cluster bootstrap annotation groups."""
    by = defaultdict(list)
    groups = {}
    for row in records:
        if row.get(metric) is not None:
            by[(row['image_id'], row['method'])].append(row[metric])
            groups[row['image_id']] = row['annotation_group_id']
    values = {k: float(np.mean(v)) for k, v in by.items()}
    methods = sorted({m for i, m in values})
    result = {'methods': {}, 'paired_differences': {}}
    for method in methods:
        ids = sorted(i for i, m in values if m == method)
        result['methods'][method] = summary([values[i, method] for i in ids], [groups[i] for i in ids], repeats, seed)
    for a, b in itertools.combinations(methods, 2):
        ids = sorted({i for i, m in values if m == a} & {i for i, m in values if m == b})
        if ids:
            result['paired_differences'][a + '-' + b] = summary([values[i, a] - values[i, b] for i in ids], [groups[i] for i in ids], repeats, seed)
    return result
