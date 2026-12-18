"""Phase 1 real-model operations. Imported/called only by explicit --run workers."""

import json
from pathlib import Path
import selectors
import subprocess
import sys
import time

import numpy as np

from .direct_text_data import SPACE, POLICY, load_dataset, save, read, digest, table, array
from .direct_text_cache import build_cache
from .direct_text_metrics import mapper_evaluate, shuffled_indices, unit_rows


def text_cache(dataset, root, resources, batch_size):
  from magenta_rt.musiccoca import MusicCoCa
  import importlib.metadata
  resources = Path(resources)
  model = MusicCoCa(resource_dir=resources, lazy=True)
  contract = {"space": SPACE, "model": "MusicCoCa Text Encoder", "dimension": 768,
              "use_mapper": False, "normalization": "none", "teacher_policy": POLICY,
              "assets": {n: digest(resources / n) for n in ("text_encoder.tflite", "spm.model")},
              "implementation_sha256": digest(Path(sys.modules[model.__module__].__file__)),
              "numpy": np.__version__, "litert": importlib.metadata.version("ai-edge-litert")}
  return build_cache(Path(root) / "text", dataset, "text", contract,
                     lambda texts: model.embed_batch_text(texts, use_mapper=False), batch_size)


def image_cache(dataset, root, name, weights, device, batch_size):
  from .encoders import create_encoder
  encoder = create_encoder(name, weights, device)
  return build_cache(Path(root) / name, dataset, name, encoder.metadata, encoder.encode, batch_size)


def checked_prediction(root, metadata, split, name):
  item = metadata["splits"][split][name]
  if item["space"] != SPACE or item["normalization"] != "none":
    raise ValueError("Only raw Text predictions can enter Mapper")
  path = Path(root) / item["array"]
  if digest(path) != item["array_sha256"]:
    raise ValueError("Text evaluation array changed")
  return np.load(path, allow_pickle=False)


def mapped_evaluation(dataset, evaluation, output, resources, shuffle_seed, model=None):
  if model is None:
    from magenta_rt.musiccoca import MusicCoCa
    model = MusicCoCa(resource_dir=resources)
  root = Path(output); root.mkdir(parents=True, exist_ok=False)
  source = Path(evaluation)
  metadata = read(source / "text_metrics.json")
  if metadata["dataset_fingerprint"] != dataset["fingerprint"]:
    raise ValueError("Mapper evaluation dataset mismatch")
  rows = read(source / "val_rows.json")
  if rows != [r for r in dataset["rows"] if r["split"] == "val"]:
    raise ValueError("Mapper conditions differ in IDs/order/split")
  names = ("oracle", "clip", "imagebind", "mean_text", "clip_prototype", "imagebind_prototype")
  conditions = {name: checked_prediction(source, metadata, "val", name) for name in names}
  permutation = shuffled_indices(rows, shuffle_seed)
  for name in ("clip", "imagebind"):
    conditions[name + "_shuffled"] = conditions[name][permutation]
  save(root / "shuffle.json", {"seed": shuffle_seed, "indices": permutation.tolist(),
       "source_ids": [rows[i]["id"] for i in permutation], "target_ids": [r["id"] for r in rows],
       "rule": "fixed random order + first cyclic shift avoiding same annotation group/image identity"})
  metrics, raw, unit, tokens = mapper_evaluate(model, conditions)
  metrics.update(dataset_fingerprint=dataset["fingerprint"], split="val",
                 models={n: digest(Path(resources) / n) for n in ("mapper.tflite", "pretrained_vector_quantizer.tflite")},
                 text_metrics_sha256=digest(source / "text_metrics.json"))
  records, relationships = [], {}
  for name in conditions:
    for suffix, values, space, normalization in (
        ("mapper_raw", raw[name], "musiccoca_audio_mapper_raw", "none"),
        ("mapper_unit", unit[name], "musiccoca_audio_mapper_unit", "l2 per vector"),
        ("rvq12", tokens[name], "musiccoca_style_tokens_12", "not applicable")):
      file = root / f"{name}__{suffix}.npy"
      array(file, values)
      save(root / f"{name}__{suffix}.json", {"space": space, "normalization": normalization,
           "shape": list(values.shape), "dtype": str(values.dtype), "file": file.name,
           "sha256": digest(file), "mapper_seed": 0, "ids": [r["id"] for r in rows]})
    tc = np.sum(unit_rows(conditions[name]) * unit_rows(conditions["oracle"]), axis=1).clip(-1, 1)
    mc = np.sum(unit_rows(unit[name]) * unit_rows(unit["oracle"]), axis=1).clip(-1, 1)
    matches = tokens[name] == tokens["oracle"]
    for i, row in enumerate(rows):
      records.append({"method": name, "id": row["id"], "text_cosine": float(tc[i]),
                      "mapper_unit_cosine": float(mc[i]), "rvq6_match": float(matches[i, :6].mean()),
                      "rvq12_match": float(matches[i].mean())})
    relationships[name] = {"text_vs_mapper_cosine_pearson": float(np.corrcoef(tc, mc)[0, 1])
                           if tc.std() > 1e-12 and mc.std() > 1e-12 else None}
  table(root / "text_mapper_relationship.csv", records)
  metrics["text_mapper_relationship"] = relationships
  save(root / "mapper_metrics.json", metrics)
  return metrics


def mapper_server(resources):
  """Persistent CPU LiteRT process for actual online cross-environment timing."""
  from magenta_rt.musiccoca import MusicCoCa
  from scripts.mrt2_mapper_phase0 import unit
  model = MusicCoCa(resource_dir=resources)
  print(json.dumps({"ready": True}), flush=True)
  for line in sys.stdin:
    request = json.loads(line)
    if request.get("close"):
      return
    text = np.asarray(request["text"], np.float32)
    start = time.perf_counter()
    raw = model.map_text_embeddings(text, seed=0, normalize=False, input_space=SPACE)
    mapped_at = time.perf_counter()
    normalized = unit(raw)
    unit_at = time.perf_counter()
    tokens = model.tokenize(normalized)
    rvq_at = time.perf_counter()
    print(json.dumps({"mapper": mapped_at - start, "l2": unit_at - mapped_at,
                      "rvq": rvq_at - unit_at, "tokens": tokens.tolist(), "mapper_seed": 0}), flush=True)


def latency(cfg, dataset, run_root, resources, mrt_python, script, weights, configs):
  from .encoders import create_encoder, encoder_identity
  from .direct_text_training import TextPredictor
  root = Path(run_root)
  output = root / "evaluation/latency.json"
  row = next(r for r in dataset["rows"] if r["split"] == "val")
  results = {"sample_id": row["id"], "batch_size": 1, "cache_used": False,
             "device": cfg["image_device"], "mapper_provider": "LiteRT defaults; no explicit GPU delegate; see server stderr",
             "scope": "actual image decode+encoder+MLP+JSON IPC+Mapper+L2+RVQ; no MRT2",
             "models": {}}
  for name in ("clip", "imagebind"):
    # A new server per model provides first-invoke Mapper/RVQ timings as well.
    with (root / f"logs/latency_{name}_mapper_stderr.log").open("x") as error:
      start = time.perf_counter()
      process = subprocess.Popen([str(mrt_python), "-B", str(script), "--run", "--mapper-server", "--config", str(configs)],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error, text=True, bufsize=1)
      def receive():
        with selectors.DefaultSelector() as selector:
          selector.register(process.stdout, selectors.EVENT_READ)
          if not selector.select(cfg["latency_timeout_seconds"]):
            raise TimeoutError("Mapper latency server timeout")
        line = process.stdout.readline()
        if not line:
          raise RuntimeError("Mapper latency server exited; see stderr log")
        return json.loads(line)
      try:
        if not receive().get("ready"):
          raise RuntimeError("Mapper server protocol error")
        encoder = create_encoder(name, weights[name], cfg["image_device"])
        predictor = TextPredictor(root / name / "best.pt", cfg["image_device"])
        if encoder_identity(encoder.metadata) != encoder_identity(predictor.cp["image_contract"]):
          raise ValueError("Online encoder identity differs from checkpoint")
        initialization = time.perf_counter() - start
        samples = []
        for i in range(cfg["latency_repeats"] + 1):
          t0 = time.perf_counter()
          feature = encoder.encode([row["image_path"]])
          t1 = time.perf_counter()
          prediction = predictor.predict(feature)[0]
          t2 = time.perf_counter()
          process.stdin.write(json.dumps({"text": prediction.tolist()}) + "\n"); process.stdin.flush()
          mapped = receive()
          t3 = time.perf_counter()
          samples.append({"image_encoder": t1 - t0, "projection": t2 - t1,
                          "mapper": mapped["mapper"], "l2": mapped["l2"], "rvq": mapped["rvq"],
                          "rpc_roundtrip": t3 - t2, "image_to_rvq": t3 - t0})
        warm = {k: {"median_seconds": float(np.median([s[k] for s in samples[1:]])),
                    "p95_seconds": float(np.percentile([s[k] for s in samples[1:]], 95))}
                for k in samples[0]}
        results["models"][name] = {"initialization_seconds": initialization,
            "cold_first_request": samples[0], "warm": warm, "warm_samples": samples[1:],
            "cold_definition": "New frozen encoder/MLP and CPU Mapper server; OS caches/imports may be warm. Initialization includes local weight SHA checks.",
            "cold_image_to_rvq_including_initialization": initialization + samples[0]["image_to_rvq"],
            "provider": encoder.metadata, "includes_ipc": True}
        process.stdin.write('{"close":true}\n'); process.stdin.flush()
        if process.wait(timeout=30) != 0:
          raise RuntimeError("Mapper latency server failed")
      finally:
        if process.poll() is None:
          process.terminate()
          try:
            process.wait(timeout=10)
          except subprocess.TimeoutExpired:
            process.kill(); process.wait()
        for pipe in (process.stdin, process.stdout):
          pipe.close()
      del encoder, predictor
      import gc
      gc.collect()
      import torch
      if torch.cuda.is_available():
        torch.cuda.empty_cache()
  save(output, results)
  return results
