"""Within-method changes only. Token IDs are categorical, not distances."""
import numpy as np


def vector(value):
    z = np.asarray(value, dtype=np.float64)
    if z.shape != (768,) or not np.isfinite(z).all() or np.linalg.norm(z) <= 1e-12:
        raise ValueError('Expected finite, nonzero 768D vector')
    return z


def changes(clean, perturbed):
    a, b = vector(clean['embedding']), vector(perturbed['embedding'])
    x, y = np.asarray(clean['rvq6']), np.asarray(perturbed['rvq6'])
    for t in (x, y):
        if t.shape != (6,) or t.dtype.kind not in 'iu' or (t < 0).any() or (t >= 1024).any():
            raise ValueError('Expected six categorical RVQ IDs in [0,1024)')
    u, v = vector(clean['reconstruction6']), vector(perturbed['reconstruction6'])
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    ca, cb = clean.get('tags'), perturbed.get('tags')
    out = {'embedding_jitter': float(1-np.clip(a@b/norm_a/norm_b, -1, 1)),
           'embedding_l2': float(np.linalg.norm(a-b)), 'norm_ratio': float(norm_b/norm_a),
           'norm_difference': float(norm_b-norm_a), 'rvq_flip_rate': float(np.mean(x != y)),
           'any_flip': int(np.any(x != y)), 'rvq_exact_match': int(np.array_equal(x, y)),
           'reconstruction6_jitter': float(1-np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v), -1, 1)),
           'reconstruction6_l2': float(np.linalg.norm(u-v)),
           'per_level_flip': (x != y).astype(int).tolist()}
    if ca is not None and cb is not None:
        aa, bb = set(ca), set(cb)
        if not aa or not bb: raise ValueError('Empty VLM tags')
        out.update(tag_jaccard=len(aa & bb)/len(aa | bb), tag_set_exact=int(aa == bb),
                   tag_order_exact=int(ca == cb), tags_added=sorted(bb-aa), tags_removed=sorted(aa-bb),
                   tag_order_only_changed=int(aa == bb and ca != cb))
    return out
