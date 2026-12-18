"""Immutable Direct-Text caches, deliberately incompatible with Audio caches."""

from pathlib import Path
import logging
import time

import numpy as np

from .direct_text_data import (SCHEMA, SPACE, POLICY, read, save, digest, identity, array)


def valid_vectors(values, count, dim):
  a = np.asarray(values)
  if (a.shape != (count, dim) or a.dtype != np.float32 or not np.all(np.isfinite(a)) or
      np.any(np.linalg.norm(a, axis=-1) <= 1e-12)):
    raise ValueError(f"Expected finite nonzero float32[{count},{dim}]")
  return a


def open_cache(path, dataset, kind, contract=None):
  root = Path(path)
  m = read(root / "manifest.json")
  dimension = 768 if kind == "text" else {"clip": 512, "imagebind": 1024}[kind]
  if (m.get("schema") != SCHEMA or m.get("status") != "complete" or m.get("kind") != kind or
      m.get("space") != (SPACE if kind == "text" else f"{kind}_image_l2") or
      m.get("dataset_fingerprint") != dataset["fingerprint"] or
      m.get("ids") != [r["id"] for r in dataset["rows"]] or
      m.get("fingerprint") != identity({k: v for k, v in m.items() if k != "fingerprint"}) or
      (contract is not None and m.get("contract") != contract)):
    raise ValueError("Cache dataset/ID/space/model/preprocessing mismatch; no silent reuse")
  if m.get("normalization") != ("none" if kind == "text" else "l2"):
    raise ValueError("Incorrect cache normalization")
  if kind == "text" and (m["contract"].get("use_mapper") is not False or
                          m["contract"].get("teacher_policy") != POLICY):
    raise ValueError("Raw Text teacher contract required")
  if digest(root / "features.npy") != m["features_sha256"]:
    raise ValueError("Cache array SHA mismatch")
  values = valid_vectors(np.load(root / "features.npy", allow_pickle=False), len(dataset["rows"]), dimension)
  if kind != "text" and not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5):
    raise ValueError("Image feature cache is not L2 normalized")
  return values, m


def build_cache(path, dataset, kind, contract, encode, batch_size=16):
  root = Path(path)
  if root.exists():
    return open_cache(root, dataset, kind, contract)
  if batch_size < 1:
    raise ValueError("batch_size must be positive")
  root.mkdir(parents=True, exist_ok=False)
  rows = dataset["rows"]
  dimension = 768 if kind == "text" else {"clip": 512, "imagebind": 1024}[kind]
  key_name = "teacher_key" if kind == "text" else "image_key"
  unique = {}
  for row in rows:
    unique.setdefault(row[key_name], row)
  items = list(unique.items())
  vectors, timings = {}, []
  for offset in range(0, len(items), batch_size):
    batch = items[offset:offset + batch_size]
    if kind != "text":
      for _, row in batch:
        if digest(row["image_path"]) != row["image_sha256"]:
          raise ValueError("Dataset image changed since audit")
    start = time.perf_counter()
    inputs = [r["encoder_text"] if kind == "text" else r["image_path"] for _, r in batch]
    result = valid_vectors(encode(inputs), len(batch), dimension)
    timings.append({"count": len(batch), "seconds": time.perf_counter() - start})
    for (key, _), vector in zip(batch, result):
      vectors[key] = vector.copy()
    if offset % (16 * batch_size) == 0 or offset + len(batch) == len(items):
      logging.getLogger(__name__).info("%s cache: %d / %d unique inputs", kind, offset + len(batch), len(items))
  result = np.stack([vectors[r[key_name]] for r in rows])
  if kind != "text" and not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-5):
    raise ValueError("Expected image adapter L2 features")
  array(root / "features.npy", result)
  m = {"schema": SCHEMA, "status": "complete", "kind": kind,
       "space": SPACE if kind == "text" else f"{kind}_image_l2",
       "normalization": "none" if kind == "text" else "l2", "contract": contract,
       "dataset_fingerprint": dataset["fingerprint"], "shape": list(result.shape), "dtype": "float32",
       "ids": [r["id"] for r in rows], "splits": [r["split"] for r in rows],
       "features_sha256": digest(root / "features.npy"), "unique_inputs": len(unique),
       "batch_timings": timings, "timing_scope": "cache extraction only, not online inference"}
  m["fingerprint"] = identity(m)
  save(root / "manifest.json", m)
  return open_cache(root, dataset, kind, contract)
