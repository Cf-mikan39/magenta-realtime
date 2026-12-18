"""Shared-gallery multi-positive Text metrics and Mapper/RVQ diagnostics."""

from collections import defaultdict
import math
import numpy as np


def unit_rows(values):
  values = np.asarray(values, dtype=np.float64)
  norms = np.linalg.norm(values, axis=-1, keepdims=True)
  if np.any(norms <= 1e-12) or not np.all(np.isfinite(norms)):
    raise ValueError("Undefined zero/nonfinite cosine vector")
  return values / norms


def embedding_metrics(predicted, target, train_mean):
  p, t = np.asarray(predicted, np.float64), np.asarray(target, np.float64)
  if p.shape != t.shape or p.ndim != 2 or p.shape[1] != 768 or not np.all(np.isfinite(p)):
    raise ValueError("Embedding metric shape/finite mismatch")
  pn, tn = np.linalg.norm(p, axis=1), np.linalg.norm(t, axis=1)
  cos = np.sum(unit_rows(p) * unit_rows(t), axis=1).clip(-1, 1)
  pc, tc = p - train_mean, t - train_mean
  pcn, tcn = np.linalg.norm(pc, axis=1), np.linalg.norm(tc, axis=1)
  defined = (pcn > 1e-8) & (tcn > 1e-8)
  centered = np.clip(np.sum(pc[defined] * tc[defined], axis=1) / (pcn[defined] * tcn[defined]), -1, 1)
  mse = np.mean((p - t)**2)
  pv, tv = float(p.var(0).mean()), float(t.var(0).mean())
  return {"count": len(p), "mse": float(mse), "cosine": float(cos.mean()),
          "reference_loss": float(mse + .1 * (1 - cos.mean())),
          "centered_cosine": float(centered.mean()) if len(centered) else None,
          "centered_defined_count": int(defined.sum()), "centered_excluded_count": int((~defined).sum()),
          "center": "Train teacher pair-weighted mean; same center for all methods/splits",
          "l2_distance": float(np.linalg.norm(p - t, axis=1).mean()),
          "norm_rmse": float(np.sqrt(np.mean((pn - tn)**2))),
          "predicted_norm_mean": float(pn.mean()), "teacher_norm_mean": float(tn.mean()),
          "predicted_variance": pv, "teacher_variance": tv,
          "variance_ratio": pv / tv if tv > 1e-20 else None}


def retrieval(predicted, teachers, rows):
  """One query per pixel identity; gallery unique by effective Text token IDs.

  Positives are all known labels for the same image OR annotation group within
  this split. Shared by all methods; no Test or label-based candidate picking.
  """
  if len(rows) != len(predicted) or len(rows) != len(teachers):
    raise ValueError("Retrieval row mismatch")
  gallery, keys, lookup = [], [], {}
  group_labels, image_labels, queries, image_groups = defaultdict(set), defaultdict(set), {}, defaultdict(set)
  for i, row in enumerate(rows):
    key = row["teacher_key"]
    if key not in lookup:
      lookup[key] = len(keys); keys.append(key); gallery.append(teachers[i])
    group_labels[row["group_id"]].add(key)
    image_labels[row["image_key"]].add(key)
    image_groups[row["image_key"]].add(row["group_id"])
    queries.setdefault(row["image_key"], i)
  gallery = unit_rows(gallery)
  qkeys = list(queries)
  q = unit_rows(np.asarray(predicted)[list(queries.values())])
  hits, expected, details = {k: [] for k in (1, 5, 10)}, {k: [] for k in (1, 5, 10)}, []
  for offset in range(0, len(q), 64):
    similarities = q[offset:offset + 64] @ gallery.T
    for local, key in enumerate(qkeys[offset:offset + 64]):
      labels = set(image_labels[key])
      for gid in image_groups[key]:
        labels.update(group_labels[gid])
      positives = {lookup[k] for k in labels}
      order = np.argsort(-similarities[local], kind="stable")
      rank = int(np.flatnonzero(np.isin(order, list(positives)))[0]) + 1
      for k in hits:
        n, m, kk = len(keys), len(positives), min(k, len(keys))
        expected[k].append(1 - math.prod((n - m - j) / (n - j) for j in range(kk))
                           if kk <= n - m else 1.)
        hits[k].append(rank <= k)
      i = queries[key]
      details.append({"id": rows[i]["id"], "image_key": key, "rank": rank,
                      "positive_count": len(positives),
                      "paired_cosine": float(np.dot(q[offset + local], unit_rows(np.asarray(teachers[i])[None])[0]))})
  return {"gallery_size": len(keys), "gallery_keys": keys, "unique_image_queries": len(q),
          "recall": {str(k): float(np.mean(v)) for k, v in hits.items()},
          "random_expected_recall": {str(k): float(np.mean(v)) for k, v in expected.items()},
          "positive_definition": "same pixel identity or annotation group; unique effective Text targets; split-local",
          "tie_policy": "stable gallery first-occurrence order", "rows": details}


def prototype(train_features, train_teachers, train_rows, features, rows):
  """Nearest Train image feature -> its real Text. No query teacher used.

  For Train queries exclude own annotation group AND same image content.
  """
  gallery, queries = unit_rows(train_features), unit_rows(features)
  chosen, values = [], []
  for offset in range(0, len(rows), 64):
    scores = queries[offset:offset + 64] @ gallery.T
    for local, row in enumerate(rows[offset:offset + 64]):
      forbidden = np.array([r["group_id"] == row["group_id"] or r["image_key"] == row["image_key"] for r in train_rows])
      scores[local, forbidden] = -np.inf
      if not np.any(np.isfinite(scores[local])):
        raise ValueError("No allowed Train prototype candidate")
      i = int(np.argmax(scores[local]))
      chosen.append({"query_id": row["id"], "train_candidate_id": train_rows[i]["id"],
                     "image_cosine": float(scores[local, i])})
      values.append(train_teachers[i])
  return np.stack(values), chosen


def shuffled_indices(rows, seed=42):
  """Deterministic bijection with no same annotation group or image content."""
  n = len(rows)
  if n < 2:
    raise ValueError("Need >=2 rows for shuffled control")
  order = np.random.RandomState(seed).permutation(n)
  for shift in range(1, n):
    perm = np.empty(n, dtype=np.int64)
    perm[order] = np.roll(order, shift)
    if all(rows[i]["group_id"] != rows[j]["group_id"] and rows[i]["image_key"] != rows[j]["image_key"]
           for i, j in enumerate(perm)):
      return perm
  raise ValueError("No group/image-disjoint cyclic permutation; no fallback to invalid shuffle")


def token_metrics(tokens, oracle):
  t, o = np.asarray(tokens), np.asarray(oracle)
  if (t.shape != o.shape or t.ndim != 2 or t.shape[1] != 12 or
      not np.issubdtype(t.dtype, np.integer) or np.any(t < 0) or np.any(t >= 1024)):
    raise ValueError("Invalid RVQ int[N,12]/vocabulary contract")
  match = t == o
  levels = []
  for i in range(12):
    ids, counts = np.unique(t[:, i], return_counts=True)
    p = counts / len(t)
    levels.append({"level": i + 1, "unique_tokens": len(ids),
                   "entropy_bits": float(-np.sum(p * np.log2(p))),
                   "histogram": {str(k): int(v) for k, v in zip(ids, counts)}})
  return {"position_match_first6": float(match[:, :6].mean()),
          "position_match_all12": float(match.mean()),
          "sequence_exact_first6": float(match[:, :6].all(1).mean()),
          "sequence_exact_all12": float(match.all(1).mean()),
          "unique_sequences_first6": len({tuple(r[:6]) for r in t}),
          "unique_sequences_all12": len({tuple(r) for r in t}),
          "mean_entropy_first6": float(np.mean([r['entropy_bits'] for r in levels[:6]])),
          "per_level": levels, "warning": "Condition reproduction only, not musical quality"}


def mapper_evaluate(model, conditions, oracle_name="oracle"):
  raw, unit, tokens, times, memo = {}, {}, {}, {}, {}
  for name, text in conditions.items():
    outputs, timings = [], []
    for vector in np.asarray(text):
      key = vector.tobytes()
      if key not in memo:
        import time
        start = time.perf_counter()
        value = model.map_text_embeddings(vector, seed=0, normalize=False, input_space="musiccoca_text_raw")
        memo[key] = value.copy()
        timings.append(time.perf_counter() - start)
      outputs.append(memo[key])
    raw[name] = np.stack(outputs).astype(np.float32)
    # Exact official per-vector float32 normalization (not axis-wise reduction).
    unit[name] = np.stack([v / np.linalg.norm(v) for v in raw[name]]).astype(np.float32)
    if not np.all(np.isfinite(unit[name])):
      raise ValueError("Invalid Mapper normalization")
    tokens[name] = np.asarray(model.tokenize(unit[name]))
    times[name] = {"new_unique_mapper_calls": len(timings), "seconds": float(sum(timings)), "cache_key": "exact float32 Text bytes; seed0 and same instance"}
  oracle = unit[oracle_name]
  mean = oracle.mean(0)
  results = {}
  for name in conditions:
    metrics = embedding_metrics(unit[name], oracle, mean)
    for key in list(metrics):
      if key.startswith("center"):
        metrics.pop(key)
    results[name] = {"embedding": metrics,
                     "raw_norm_mean": float(np.linalg.norm(raw[name], axis=1).mean()),
                     "raw_norm_min": float(np.linalg.norm(raw[name], axis=1).min()),
                     "raw_norm_max": float(np.linalg.norm(raw[name], axis=1).max()),
                     "unit_norm_mean": float(np.linalg.norm(unit[name], axis=1).mean()),
                     "rvq": token_metrics(tokens[name], tokens[oracle_name])}
  return {"conditions": results, "mapper_seed": 0, "rvq_input_space": "musiccoca_audio_mapper_unit",
          "memoization": times}, raw, unit, tokens
