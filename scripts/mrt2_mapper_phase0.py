"""AGENTS16: offline Mapper/RVQ diagnostics. Real models ONLY with --run.

Imports/preflight do not import MusicCoCa, create Interpreters, or load teachers.
There are no training, download, W&B, JAX, or audio-generation code paths.
"""

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "diagnostics/configs/mrt2_mapper_phase0.json"
TESTS = {
    "a": "equivalence", "b": "seed_variation", "c": "text_variation",
    "d": "embedding_scale", "e": "rvq_scale", "f": "latency",
}
SPACES = {
    "musiccoca_text_raw": "none; raw Text Encoder output",
    "musiccoca_audio_mapper_raw": "none; raw Mapper output",
    "musiccoca_audio_mapper_unit": "float32 L2 of Mapper raw",
    "musiccoca_audio_teacher_raw": "none; mean of raw Audio windows",
    "musiccoca_audio_teacher_unit": "float32 L2 of raw Audio teacher",
}


def read(path):
  return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
  with Path(path).open("x", encoding="utf-8") as file:
    json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
    file.write("\n")


def sha(path):
  digest = hashlib.sha256()
  with Path(path).open("rb") as file:
    for part in iter(lambda: file.read(1024 * 1024), b""):
      digest.update(part)
  return digest.hexdigest()


def resolve(path):
  path = Path(path).expanduser()
  return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def load_config(path):
  cfg = read(path)
  if cfg.get("schema_version") != 1 or cfg.get("input_space") != "musiccoca_text_raw":
    raise ValueError("Only schema 1 / musiccoca_text_raw is supported")
  if (not isinstance(cfg["texts"], list) or not 10 <= len(cfg["texts"]) <= 20 or
      any(not isinstance(t, str) or not t.strip() for t in cfg["texts"]) or
      len(set(cfg["texts"])) != len(cfg["texts"])):
    raise ValueError("Use a fixed list of 10–20 distinct nonempty style texts")
  if cfg["seeds"] != [0, 1, 42] or any(type(s) is not int for s in cfg["seeds"]):
    raise ValueError("Phase 0 seeds must be [0, 1, 42]")
  for name in ("teacher_samples_per_split", "latency_warm_repeats"):
    if type(cfg[name]) is not int or not 1 <= cfg[name] <= 100:
      raise ValueError(f"{name} must be an integer in [1,100]")
  for name in ("equivalence_atol", "equivalence_rtol"):
    if (type(cfg[name]) not in (int, float) or not np.isfinite(cfg[name]) or
        not 0 <= cfg[name] <= 1e-5):
      raise ValueError(f"{name} must be finite and in [0,1e-5]")
  if cfg["scale_factors"] != [0.5, 2.0]:
    raise ValueError("Phase 0 uses fixed diagnostic scales 0.5 and 2.0")
  return cfg


def fingerprint(value):
  return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                   allow_nan=False).encode()).hexdigest()


def teacher_selection(cache, count, rvq_sha):
  """Read manifest metadata only. Never load Test arrays, even for validation."""
  manifest = read(cache / "manifest.json")
  if (manifest.get("schema_version") != 1 or manifest.get("kind") != "audio" or
      manifest.get("status") != "complete" or manifest.get("synthetic") is not False or
      manifest["contract"].get("normalization") != "raw"):
    raise ValueError("Expected a complete real raw-Audio teacher cache")
  if (manifest["fingerprint"] != fingerprint({k: v for k, v in manifest.items() if k != "fingerprint"}) or
      manifest["contract_fingerprint"] != fingerprint(manifest["contract"])):
    raise ValueError("Teacher manifest/contract fingerprint mismatch")
  assets = {a["name"]: a["sha256"] for a in manifest["contract"]["assets"]}
  if assets.get("pretrained_vector_quantizer.tflite") != rvq_sha:
    raise ValueError("Teacher RVQ differs from current RVQ")
  selected = []
  for split in ("train", "val"):
    pairs = sorted((p for p in manifest["pairs"] if p["split"] == split),
                   key=lambda p: p["pair_id"])
    if len(pairs) < count:
      raise ValueError(f"Not enough {split} teacher pairs")
    for pair in pairs[:count]:
      ref = manifest["refs"][pair["pair_id"]]
      if ref["pooling"] != "mean":
        raise ValueError("Phase 0 requires cached raw window means")
      entry = manifest["entries"][ref["key"]]
      path = (cache / entry["mean"]).resolve()
      if cache not in path.parents or not path.is_file():
        raise ValueError("Teacher array missing or outside cache")
      actual = sha(path)
      if actual != entry["sha256"]["mean"]:
        raise ValueError("Teacher array SHA mismatch")
      selected.append({"pair_id": pair["pair_id"], "split": split,
                       "path": str(path), "sha256": actual})
  return {"manifest_sha256": sha(cache / "manifest.json"),
          "fingerprint": manifest["fingerprint"], "contract": manifest["contract"],
          "selection": selected, "test_arrays_read": 0}


def preflight(cfg, output, report, *, output_reserved=False):
  """File/SHA/import availability checks only; no model class is imported."""
  if (output.exists() and not output_reserved) or report.exists():
    raise FileExistsError("Output/report exists; choose NEW --output and --report paths")
  resource = resolve(cfg["resource_dir"]) if cfg["resource_dir"] else (
      Path(os.environ.get("MAGENTA_HOME", Path.home() / "Documents/Magenta")) /
      "magenta-rt-v2/resources/musiccoca").resolve()
  required = ("mapper.tflite", "text_encoder.tflite", "pretrained_vector_quantizer.tflite")
  assets = {}
  for name in (*required, "spm.model"):
    path = resource / name
    if not path.is_file():
      raise FileNotFoundError(path)
    actual = sha(path)
    if name in required and cfg["expected_sha256"].get(name) != actual:
      raise ValueError(f"Model SHA mismatch: {name}")
    assets[name] = {"path": str(path), "sha256": actual, "bytes": path.stat().st_size}
  dependencies = {}
  for module, package in (("numpy", "numpy"), ("ai_edge_litert", "ai-edge-litert"),
      ("sentencepiece", "sentencepiece"), ("librosa", "librosa"),
      ("resampy", "resampy"), ("soundfile", "soundfile")):
    if importlib.util.find_spec(module) is None:
      raise RuntimeError(f"Missing dependency: {package}; install in the MRT2 Python environment")
    dependencies[package] = importlib.metadata.version(package)
  cache = resolve(cfg["audio_cache"])
  teachers = teacher_selection(cache, cfg["teacher_samples_per_split"],
                               assets["pretrained_vector_quantizer.tflite"]["sha256"])
  return {"status": "passed", "resource_dir": str(resource), "assets": assets,
          "dependencies": dependencies, "teachers": teachers,
          "output": str(output), "report": str(report),
          "models_loaded": False, "inference_started": False}


def unit(value):
  value = np.asarray(value)
  if value.ndim == 2:
    return np.stack([unit(row) for row in value])
  # Match the original wrapper's 1D norm (dot-based path), not axis-wise sum.
  norm = np.linalg.norm(value)
  if value.ndim != 1 or not np.all(np.isfinite(value)) or not np.isfinite(norm) or norm <= 0:
    raise ValueError("Cannot normalize nonfinite/zero embedding")
  return value / norm


def difference(a, b):
  a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
  na, nb = np.linalg.norm(a), np.linalg.norm(b)
  if not np.all(np.isfinite([na, nb])) or min(na, nb) <= 0:
    raise ValueError("Invalid comparison norm")
  return {"max_abs": float(np.max(np.abs(a - b))), "l2": float(np.linalg.norm(a - b)),
          "cosine": float(np.clip(np.dot(a, b) / (na * nb), -1, 1)),
          "norm_a": float(na), "norm_b": float(nb), "norm_difference": float(abs(na - nb))}


def token_difference(a, b):
  changed = np.flatnonzero(np.asarray(a) != np.asarray(b))
  return {"match_first6": float(np.mean(np.asarray(a)[:6] == np.asarray(b)[:6])),
          "match_all12": float(np.mean(np.asarray(a) == np.asarray(b))),
          "changed_first6": int(np.sum(changed < 6)), "changed_all12": len(changed),
          "first_changed_level_1based": int(changed[0] + 1) if len(changed) else None,
          "changed_levels_1based": (changed + 1).tolist()}


def distribution(tokens):
  values = np.asarray(tokens)
  return [{"level_1based": i + 1,
           "histogram": {str(k): int(v) for k, v in zip(*np.unique(values[:, i], return_counts=True))}}
          for i in range(12)]


def statistics(values):
  values = np.asarray(values)
  norms = np.linalg.norm(values, axis=-1)
  return {"shape": list(values.shape), "dtype": str(values.dtype),
          "norms": norms.tolist(), "norm_mean": float(norms.mean()),
          "norm_min": float(norms.min()), "norm_max": float(norms.max()),
          "value_min": float(values.min()), "value_max": float(values.max()),
          "coordinate_min": values.min(0).tolist(), "coordinate_max": values.max(0).tolist(),
          "coordinate_variance": values.astype(np.float64).var(0).tolist(),
          "mean_coordinate_variance": float(values.astype(np.float64).var(0).mean()),
          "per_vector_coordinate_variance": values.astype(np.float64).var(-1).tolist()}


def timed(function, *args, **kwargs):
  start = time.perf_counter()
  result = function(*args, **kwargs)
  return result, time.perf_counter() - start


@contextlib.contextmanager
def stage_log(path):
  """Capture Python output and native LiteRT stderr (delegate/runtime messages)."""
  with path.open("x", encoding="utf-8") as log:
    saved_stderr = os.dup(2)
    try:
      sys.stderr.flush()
      os.dup2(log.fileno(), 2)
      with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        yield log
    finally:
      log.flush()
      os.dup2(saved_stderr, 2)
      os.close(saved_stderr)


class Diagnostics:
  def __init__(self, model, cfg, root, environment, model_factory):
    self.model, self.cfg, self.root = model, cfg, root
    self.environment, self.model_factory = environment, model_factory
    self.text_raw = None
    self.raw, self.mapped_unit, self.raw_tokens, self.unit_tokens = {}, {}, {}, {}
    self.groups = {}

  def quantize(self, values):
    tokens = np.asarray(self.model.tokenize(values))
    if (tokens.shape != np.asarray(values).shape[:-1] + (12,) or
        not np.issubdtype(tokens.dtype, np.integer) or np.any(tokens < 0) or np.any(tokens >= 1024)):
      raise ValueError("RVQ output violates int[12], vocabulary=1024 contract")
    return tokens

  def array(self, name, values, space, **extra):
    if space not in SPACES:
      raise ValueError("Unsupported embedding space")
    values = np.asarray(values)
    if (values.dtype != np.float32 or values.ndim not in (1, 2) or
        values.shape[-1] != 768 or not np.all(np.isfinite(values))):
      raise ValueError("Invalid saved embedding")
    path = self.root / f"{name}.npy"
    with path.open("xb") as file:
      np.save(file, values, allow_pickle=False)
    metadata = {"space": space, "normalization": SPACES[space],
                "shape": list(values.shape), "dtype": str(values.dtype),
                "file": path.name, "sha256": sha(path), **extra}
    if "diagnostic_transform" in extra:
      metadata.update({"source_space": space,
                       "space": f"{space}__diagnostic_{extra['diagnostic_transform']}",
                       "normalization": extra["effective_normalization"]})
    save(self.root / f"{name}.json", metadata)
    return metadata

  def test_a(self):
    self.text_raw = self.model.embed_batch_text(self.cfg["texts"], use_mapper=False)
    arrays = [self.array("musiccoca_text_raw", self.text_raw, "musiccoca_text_raw")]
    rows = []
    for seed in self.cfg["seeds"]:
      old = self.model.embed_batch_text(self.cfg["texts"], use_mapper=True, seed=seed)
      raw = self.model.map_text_embeddings(self.text_raw, seed=seed, normalize=False,
                                           input_space=self.cfg["input_space"])
      new = self.model.map_text_embeddings(self.text_raw, seed=seed, normalize=True)
      repeated = self.model.map_text_embeddings(self.text_raw, seed=seed, normalize=True)
      expected_unit = np.stack([unit(row) for row in raw])
      old_tokens, new_tokens = self.quantize(old), self.quantize(new)
      for i, text in enumerate(self.cfg["texts"]):
        equal = (np.allclose(old[i], new[i], atol=self.cfg["equivalence_atol"],
                            rtol=self.cfg["equivalence_rtol"]) and
                 np.array_equal(old_tokens[i], new_tokens[i]) and
                 np.array_equal(new[i], repeated[i]) and np.array_equal(new[i], expected_unit[i]))
        rows.append({"text": text, "seed": seed, "passed": bool(equal),
                     "bitwise_equal": bool(np.array_equal(old[i], new[i])),
                     "repeated_equal": bool(np.array_equal(new[i], repeated[i])),
                     "raw_unit_equal": bool(np.array_equal(new[i], expected_unit[i])),
                     **difference(old[i], new[i]),
                     "rvq": token_difference(old_tokens[i], new_tokens[i]),
                     "old_tokens": old_tokens[i].tolist(), "new_tokens": new_tokens[i].tolist()})
      self.raw[seed], self.mapped_unit[seed] = raw, new
      for name, values, space in (("raw", raw, "musiccoca_audio_mapper_raw"),
                                  ("unit", new, "musiccoca_audio_mapper_unit")):
        arrays.append(self.array(f"{space}_seed{seed}", values, space, seed=seed))
      self.unit_tokens[seed] = new_tokens
    return {"status": "passed" if all(r["passed"] for r in rows) else "failed",
            "rows": rows, "arrays": arrays,
            "tolerance": {"atol": self.cfg["equivalence_atol"], "rtol": self.cfg["equivalence_rtol"]},
            "note": "Shared Mapper arithmetic; Mock tests separately compare the pre-refactor reference algorithm. Nonzero differences need investigation before Phase 1."}

  def test_b(self):
    for seed in self.cfg["seeds"]:
      self.raw_tokens[seed] = self.quantize(self.raw[seed])
    rows = []
    for i, text in enumerate(self.cfg["texts"]):
      for a, b in itertools.combinations(self.cfg["seeds"], 2):
        rows.append({"text": text, "seed_a": a, "seed_b": b,
                     "raw": difference(self.raw[a][i], self.raw[b][i]),
                     "unit": difference(self.mapped_unit[a][i], self.mapped_unit[b][i]),
                     "raw_rvq": token_difference(self.raw_tokens[a][i], self.raw_tokens[b][i]),
                     "unit_rvq": token_difference(self.unit_tokens[a][i], self.unit_tokens[b][i])})
    return {"status": "passed", "rows": rows,
            "tokens": {str(s): {"raw": self.raw_tokens[s].tolist(), "unit": self.unit_tokens[s].tolist()}
                       for s in self.cfg["seeds"]},
            "norms": {str(s): {"raw": np.linalg.norm(self.raw[s], axis=-1).tolist(),
                              "unit": np.linalg.norm(self.mapped_unit[s], axis=-1).tolist()}
                      for s in self.cfg["seeds"]},
            "interpretation": "Embedding/token diversity does not establish appropriate musical diversity."}

  def test_c(self):
    rows = []
    for i, j in itertools.combinations(range(len(self.cfg["texts"])), 2):
      rows.append({"text_a": self.cfg["texts"][i], "text_b": self.cfg["texts"][j], "seed": 0,
                   "text_raw": difference(self.text_raw[i], self.text_raw[j]),
                   "mapper_raw": difference(self.raw[0][i], self.raw[0][j]),
                   "mapper_unit": difference(self.mapped_unit[0][i], self.mapped_unit[0][j]),
                   "raw_rvq": token_difference(self.raw_tokens[0][i], self.raw_tokens[0][j]),
                   "unit_rvq": token_difference(self.unit_tokens[0][i], self.unit_tokens[0][j])})
    return {"status": "passed", "seed": 0, "rows": rows,
            "norms": {"text_raw": np.linalg.norm(self.text_raw, axis=-1).tolist(),
                      "mapper_raw": np.linalg.norm(self.raw[0], axis=-1).tolist(),
                      "mapper_unit": np.linalg.norm(self.mapped_unit[0], axis=-1).tolist()},
            "per_level_distributions": {"raw": distribution(self.raw_tokens[0]),
                                         "unit": distribution(self.unit_tokens[0])},
            "interpretation": "Different vectors/tokens do not demonstrate genre/emotion correctness."}

  def test_d(self):
    selection = self.environment["preflight"]["teachers"]["selection"]
    teachers = []
    for item in selection:
      if item["split"] not in ("train", "val") or sha(item["path"]) != item["sha256"]:
        raise ValueError("Forbidden split or changed teacher array")
      vector = np.load(item["path"], allow_pickle=False)
      if vector.shape != (768,) or vector.dtype != np.float32 or not np.all(np.isfinite(vector)):
        raise ValueError("Invalid raw Audio teacher")
      teachers.append(vector)
    teacher = np.stack(teachers)
    self.groups = {"musiccoca_text_raw": self.text_raw,
                   "musiccoca_audio_mapper_raw": self.raw[0],
                   "musiccoca_audio_mapper_unit": self.mapped_unit[0],
                   "musiccoca_audio_teacher_raw": teacher,
                   "musiccoca_audio_teacher_unit": np.stack([unit(v) for v in teacher])}
    rows = {}
    for space, values in self.groups.items():
      if "teacher" in space:
        self.array(space, values, space, samples=selection)
      tokens = self.quantize(values)
      rows[space] = {"normalization": SPACES[space], **statistics(values),
                     "tokens": tokens.tolist(), "per_level_distributions": distribution(tokens)}
    changes = {}
    for name in ("mapper", "teacher"):
      a = rows[f"musiccoca_audio_{name}_raw"]["tokens"]
      b = rows[f"musiccoca_audio_{name}_unit"]["tokens"]
      changes[name] = [token_difference(x, y) for x, y in zip(a, b)]
    return {"status": "passed", "groups": rows, "samples": selection,
            "raw_vs_unit_rvq": changes, "quantization_residual": "not_measured: public API returns tokens only",
            "interpretation": "Unpaired corpora: scale/RVQ sensitivity only, not semantic correspondence accuracy."}

  def test_e(self):
    rows = []
    for space, values in self.groups.items():
      original = self.quantize(values)
      for name, transformed in (("raw", values), ("l2_unit", np.stack([unit(v) for v in values])),
                                 ("times_0.5", values * np.float32(.5)),
                                 ("times_2", values * np.float32(2))):
        current = self.quantize(transformed)
        # Explicit derivation prevents experimental scaled arrays being mistaken for raw contracts.
        self.array(f"{space}__diagnostic_{name}", transformed, space,
                   diagnostic_transform=name, not_a_production_contract=True,
                   effective_normalization="L2 unit" if name == "l2_unit" else f"{SPACES[space]}; {name}")
        for i, (a, b) in enumerate(zip(original, current)):
          rows.append({"source_space": space, "row": i, "transform": name,
                       "norm": float(np.linalg.norm(transformed[i])),
                       "original_tokens": a.tolist(), "tokens": b.tolist(), **token_difference(a, b)})
    return {"status": "passed", "rows": rows,
            "quantization_error": "not_measured: no validated codebook reconstruction API",
            "interpretation": "No multiplier or normalization is selected as a production correction."}

  def test_f(self):
    # A fresh instance distinguishes interpreter allocation/first invoke from warm calls.
    # OS caches/imports are already warm; this is not process-cold latency.
    model = self.model_factory()
    text = self.cfg["texts"][0]
    raw_text, t_text = timed(model.embed_batch_text, [text], use_mapper=False)
    mapped, t_mapper = timed(model.map_text_embeddings, raw_text, seed=0, normalize=False)
    normalized, t_norm = timed(unit, mapped[0])
    _, t_rvq = timed(model.tokenize, normalized)
    cold = {"text_encoder": t_text, "mapper_raw_api": t_mapper, "l2": t_norm, "rvq": t_rvq}
    cold["total_sequential_components"] = sum(cold.values())
    warm = {k: [] for k in ("text_encoder", "mapper_raw_api", "l2", "rvq", "text_to_rvq")}
    for _ in range(self.cfg["latency_warm_repeats"]):
      for key, fn, args, kwargs in (
          ("text_encoder", model.embed_batch_text, ([text],), {"use_mapper": False}),
          ("mapper_raw_api", model.map_text_embeddings, (raw_text,), {"seed": 0, "normalize": False}),
          ("l2", unit, (mapped[0],), {}), ("rvq", model.tokenize, (normalized,), {})):
        _, seconds = timed(fn, *args, **kwargs)
        warm[key].append(seconds)
      _, seconds = timed(lambda: model.tokenize(model.embed_batch_text([text], use_mapper=True, seed=0)))
      warm["text_to_rvq"].append(seconds)
    delegates = {}
    for name in ("_text_encoder", "_mapper", "_quantizer"):
      interpreter = getattr(model, name, None)
      observed = []
      if interpreter is not None and hasattr(interpreter, "_get_ops_details"):
        observed = sorted({op["op_name"] for op in interpreter._get_ops_details()
                           if op.get("op_name") == "DELEGATE"})
      delegates[name] = {"observed_delegate_ops": observed,
                        "delegate_identity": "not exposed reliably by public API"}
    return {"status": "passed", "text": text, "seed": 0,
            "cold_first_use_seconds": cold,
            "cold_definition": "New interpreter per component; includes allocate/first invoke. Imports, OS/file caches already warm. Total is sum, not a separately measured cold pipeline.",
            "warm_seconds": {k: {"samples": v, "median": float(np.median(v)),
                                      "p95": float(np.percentile(v, 95))} for k, v in warm.items()},
            "provider": {"api": "ai_edge_litert.Interpreter defaults; no explicit GPU delegate",
                         "observed": delegates, "threads": "runtime default"},
            "mapper_timing_scope": "Vector API includes noise, validation, lazy load (cold), set/get and invoke; normalize=False. L2 measured separately.",
            "limitations": "No MRT2 loop, GPU contention or audio latency measured; small warm sample count."}


def environment_info(cfg, preflight_result):
  def git(*args):
    result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=10)
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
  return {"schema_version": 1, "task": "AGENTS16", "started_utc": datetime.now(timezone.utc).isoformat(),
          "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
          "machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
          "runtime_environment": {k: os.environ.get(k) for k in (
              "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS")},
          "git_commit": git("rev-parse", "HEAD"), "working_tree": git("status", "--porcelain=v1"),
          "working_diff_sha256": hashlib.sha256(git("diff", "--binary")["stdout"].encode()).hexdigest(),
          "source_sha256": {p: sha(ROOT / p) for p in (
              "magenta_rt/musiccoca.py", "scripts/mrt2_mapper_phase0.py", "scripts/run_mrt2_mapper_phase0.sh")},
          "config": cfg, "spaces": SPACES, "preflight": preflight_result,
          "mapper_seed_not_mrt2_seed": True, "mrt2_started": False, "training_started": False,
          "threading": "Single process, sequential tests, dedicated MusicCoCa instance; Mapper has per-instance RLock. Existing StyleEncoder stays seed0/string-key/single worker."}


def execute(cfg, output, report, model_factory=None):
  """Called only by explicit --run; factory injection is reserved for unit tests."""
  output.mkdir(parents=True, exist_ok=False)
  (output / "logs").mkdir()
  results, env, active = {}, None, "preflight"
  try:
    pf = preflight(cfg, output, report, output_reserved=True)
    env = environment_info(cfg, pf)
    save(output / "environment.json", env)
    save(output / "preflight.json", pf)
    (output / "logs/preflight.log").write_text("passed; file/SHA/dependency checks only\n", encoding="utf-8")
    if model_factory is None:
      # The ONLY real-model import/construction site. Preflight/dry-run never reach it.
      if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
      from magenta_rt.musiccoca import MusicCoCa
      model_factory = lambda: MusicCoCa(resource_dir=pf["resource_dir"], lazy=True)
    active = "model_initialization"
    with stage_log(output / "logs/model_initialization.log"):
      diagnostic = Diagnostics(model_factory(), cfg, output, env, model_factory)
    for key, name in TESTS.items():
      active = key
      print(f"Test {key.upper()}: {name}", flush=True)
      started = time.perf_counter()
      started_utc = datetime.now(timezone.utc).isoformat()
      with stage_log(output / f"logs/test_{key}.log") as log:
        try:
          result = getattr(diagnostic, f"test_{key}")()
        except Exception:
          traceback.print_exc()
          raise
        log.write(f"status={result['status']}; seconds={time.perf_counter() - started}\n")
      result.update({"environment": "environment.json", "environment_sha256": sha(output / "environment.json"),
                     "started_utc": started_utc, "seeds": cfg["seeds"], "texts": cfg["texts"],
                     "spaces": SPACES, "seconds": time.perf_counter() - started})
      save(output / f"test_{key}_{name}.json", result)
      results[key] = result
      if result["status"] != "passed":
        raise RuntimeError(f"Test {key.upper()} failed; stop before subsequent diagnostics/Phase 1")
    summary = {"status": "passed", "tests": {k: v["status"] for k, v in results.items()},
               "phase1": "API equivalence is necessary, not sufficient. Review scale/RVQ sensitivity before a separate Phase 1 decision."}
  except Exception as exc:
    error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    (output / "logs/failure.log").write_text(error["traceback"], encoding="utf-8")
    if env is None:
      env = environment_info(cfg, {"status": "failed", "error": error})
      env["models_loaded"] = False
      save(output / "environment.json", env)
      save(output / "preflight.json", env["preflight"])
    for key, name in TESTS.items():
      if key not in results:
        result = {"status": "failed" if key == active else "not_run",
                  "reason": f"Stopped at {active}", "error": error if key == active else None,
                  "environment": "environment.json", "environment_sha256": sha(output / "environment.json"),
                  "started_utc": env["started_utc"], "texts": cfg["texts"], "seeds": cfg["seeds"], "spaces": SPACES}
        save(output / f"test_{key}_{name}.json", result)
        results[key] = result
    summary = {"status": "failed", "failed_stage": active, "error": error,
               "tests": {k: v["status"] for k, v in results.items()}, "phase1": "STOP: resolve failed diagnostics first"}
  summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
  save(output / "summary.json", summary)
  generate_report(output, report)
  print(json.dumps({"status": summary["status"], "output": str(output), "report": str(report)}, ensure_ascii=False))
  return 0 if summary["status"] == "passed" else 1


def generate_report(output, report):
  """Report is generated only from saved run results, never at preparation time."""
  env, summary = read(output / "environment.json"), read(output / "summary.json")
  tests = {k: read(output / f"test_{k}_{v}.json") for k, v in TESTS.items()}
  def available(key):
    return tests[key]["status"] == "passed"
  lines = ["# MRT2 Mapper Phase 0 診断結果（AGENTS16）", "",
           f"実行開始UTC: {env['started_utc']}。状態: **{summary['status']}**。", "",
           f"保存先: `{output}`。設定・モデルSHA・環境・Git状態は `environment.json` を参照。", "",
           "これはEmbedding接続・スケール・RVQ感度の診断です。音楽の品質、画像適合性、リアルタイム稼働性能は測定していません。", ""]
  for i, question in enumerate((
      "新APIは既存文字列経路と一致したか？", "Seed変更はEmbeddingとRVQにどの程度影響したか？",
      "Text条件の違いはMapper/RVQへ反映されたか？", "Raw Audio教師とMapper出力のスケールはどう違うか？",
      "RVQは正規化・倍率にどの程度敏感か？", "追加のスケール変換やAPI変更は必要か？",
      "Mapperの実行時間とリアルタイム更新の可能性は？", "Phase 1を開始してよいか？"), 1):
    lines += [f"## Q{i}. {question}", ""]
    if i == 1 and available("a"):
      rows = tests["a"]["rows"]
      lines += [f"確認済み: {len(rows)}条件が許容誤差とRVQ一致の条件を通過。最大絶対差 {max(r['max_abs'] for r in rows):.9g}、完全一致 {sum(r['bitwise_equal'] for r in rows)}/{len(rows)}。",
                f"許容誤差: `{tests['a']['tolerance']}`。非ゼロの差の原因は自動では特定せず、Phase 1前に調査してください。"]
    elif i in (2, 3) and available("b" if i == 2 else "c"):
      key = "b" if i == 2 else "c"
      rows = tests[key]["rows"]
      lines += ["確認済み（条件対の平均。詳細は各JSON）:", "", "| 比較 | 平均Cosine | RVQ6一致率 | RVQ12一致率 |", "| --- | ---: | ---: | ---: |"]
      for mode in ("raw", "unit"):
        label = mode if i == 2 else f"mapper_{mode}"
        lines += [f"| {mode} | {np.mean([r[label]['cosine'] for r in rows]):.6f} | {np.mean([r[mode+'_rvq']['match_first6'] for r in rows]):.6f} | {np.mean([r[mode+'_rvq']['match_all12'] for r in rows]):.6f} |"]
      if i == 3:
        lines += [f"入力Raw Textの平均Cosine: {np.mean([r['text_raw']['cosine'] for r in rows]):.6f}。"]
      lines += ["解釈の限界: ベクトル・tokenの変化を、適切な音楽スタイルや知覚的多様性の証明とは扱いません。"]
    elif i == 4 and available("d"):
      lines += ["確認済み（無対応の異なるデータ群。意味精度の比較ではありません）:", "", "| 空間 | 平均ノルム | 平均次元分散 |", "| --- | ---: | ---: |"]
      for space, group in tests["d"]["groups"].items():
        lines += [f"| {space} | {group['norm_mean']:.6f} | {group['mean_coordinate_variance']:.6g} |"]
      lines += ["RVQ段別の分布・Raw/Unit間token変化はTest D JSONに保存。量子化残差は未実施（検証済み復号APIなし）。"]
    elif i == 5 and available("e"):
      lines += ["確認済み（各元入力との比較平均）:", "", "| 元空間 | 変換 | RVQ6一致 | RVQ12一致 | 平均変化段数12 |", "| --- | --- | ---: | ---: | ---: |"]
      rows = tests["e"]["rows"]
      for space, transform in sorted({(r["source_space"], r["transform"]) for r in rows}):
        subset = [r for r in rows if r["source_space"] == space and r["transform"] == transform]
        lines += [f"| {space} | {transform} | {np.mean([r['match_first6'] for r in subset]):.6f} | {np.mean([r['match_all12'] for r in subset]):.6f} | {np.mean([r['changed_all12'] for r in subset]):.3f} |"]
      lines += ["倍率・正規化は診断条件です。正式な補正として採用しません。"]
    elif i == 6:
      lines += ["既存と互換のUnit出力と、診断専用Raw出力をAPIで分離しました。追加スケール変換の必要性・有効性は未確定です。結果が良く見える倍率だけを選ぶ判断は行いません。"]
    elif i == 7 and available("f"):
      lines += ["確認済み（秒）:", "", "| 処理 | Warm中央値 | Warm p95 |", "| --- | ---: | ---: |"]
      for name, metrics in tests["f"]["warm_seconds"].items():
        lines += [f"| {name} | {metrics['median']:.6f} | {metrics['p95']:.6f} |"]
      lines += [f"Cold定義: {tests['f']['cold_definition']}", f"Cold値: `{tests['f']['cold_first_use_seconds']}`。",
                "Mapperは事前Text入力のAPI時間で、検証・noise生成・set/getを含みます。専用GPU delegateは指定していません。",
                "推測: 更新間隔の候補判断には使えます。未確認: MRT2稼働中の競合、音切れ、画像入力込みの遅延。リアルタイム適性は断定できません。"]
    elif i == 8:
      lines += (["接続テストは通過しました。ただし開始判断は保留です。Test B〜Eの条件反応・スケール・token集中を確認し、Text教師契約を固定した上で別作業として小規模学習を検討してください。学習の成功や音楽品質は未検証です。"]
                if summary["status"] == "passed" else ["開始を推奨しません。失敗・未実施の診断を解決し、特にTest Aの一致を確認してください。"])
    else:
      lines += ["未実施または失敗。数値を推定していません。各Test JSONとlogsを確認してください。"]
    lines += [""]
  if summary["status"] != "passed":
    lines += ["## 失敗内容", "", f"`{summary.get('failed_stage')}`: {summary.get('error', {}).get('message')}", ""]
  report.parent.mkdir(parents=True, exist_ok=True)
  with report.open("x", encoding="utf-8") as file:
    file.write("\n".join(lines))


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument("--dry-run", action="store_true", help="Read-only checks; default")
  mode.add_argument("--run", action="store_true", help="Explicitly start real-model Tests A–F")
  parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
  parser.add_argument("--output", type=Path)
  parser.add_argument("--report", type=Path)
  args = parser.parse_args(argv)
  cfg = load_config(args.config)
  output, report = resolve(args.output or cfg["output_dir"]), resolve(args.report or cfg["report"])
  if not args.run:
    pf = preflight(cfg, output, report)
    print(json.dumps({"mode": "dry-run", "config": str(args.config.resolve()),
                      "plan": ["preflight", *[f"Test {k.upper()}: {v}" for k, v in TESTS.items()], "report"],
                      "seeds": cfg["seeds"], "texts": cfg["texts"], "preflight": pf,
                      "writes": False, "inference": False}, ensure_ascii=False, indent=2))
    return 0
  return execute(cfg, output, report)


if __name__ == "__main__":
  try:
    sys.exit(main())
  except Exception:
    traceback.print_exc()
    sys.exit(1)
