"""Run the fixed Art2Mus experiment with validation gates and local measurements.

Uses the existing Projection APIs in their respective Python environments.
No downloads, resplitting, EMID processing, or realtime-model changes.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
CSV = REPO / "outputs/projection/data_prep_20261109/prepared/art2mus/pairs.csv"
CSV_SHA = "6e2266bc1132713118a870060f26e5c9d711f16c71595084251b4c559a01dc8e"
PROJ = REPO.parent / ".venv-projection/bin/python"
MRT = REPO.parent / ".venv/bin/python"
RETRY_FAILED = False


def save(path, value):
  path = Path(path)
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
  temporary.replace(path)


def read(path):
  return json.loads(Path(path).read_text())


def descendants(pid):
  result, pending = {pid}, [pid]
  while pending:
    try:
      children = Path(f"/proc/{pending.pop()}/task").glob("*/children")
      for file in children:
        for value in file.read_text().split():
          child = int(value)
          if child not in result:
            result.add(child); pending.append(child)
    except (OSError, ProcessLookupError):
      continue
  return result


def step(root, name, python, arguments, gpu=False):
  folder = root / "stages"
  folder.mkdir(exist_ok=True)
  metadata = folder / (name + ".json")
  attempts = sorted(folder.glob(name + "_retry*.json"))
  if attempts:
    metadata = attempts[-1]
  command = [str(python), "-B", *map(str, arguments)]
  if metadata.exists():
    previous = read(metadata)
    if previous["command"] != command:
      raise ValueError(f"Stage {name} already exists with different conditions")
    if previous["status"] == "complete":
      print("REUSE", name, flush=True)
      return
    if previous["status"] != "failed" or not RETRY_FAILED:
      raise ValueError(f"Stage {name} previously failed; inspect and explicitly use --retry-failed")
    if "--output-dir" in command and Path(command[command.index("--output-dir") + 1]).exists():
      raise ValueError("Failed stage has a partial output directory; preserve it and select a new destination")
    metadata = folder / (name + f"_retry{len(attempts) + 1:03d}.json")
  env = os.environ.copy()
  env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
      TF_NUM_INTRAOP_THREADS="4", TF_NUM_INTEROP_THREADS="1", PYTHONUNBUFFERED="1",
      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
  if not gpu:
    env["CUDA_VISIBLE_DEVICES"] = ""
  record = {"command": command, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_sampling": "nvidia-smi process memory sampled at ~1 second; includes context overhead"}
  save(metadata, record)
  started, gpu_peak, rss_peak, samples = time.perf_counter(), 0, 0, 0
  print("START", name, flush=True)
  with metadata.with_suffix(".log").open("x") as log:
    process = subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    while process.poll() is None:
      pids = descendants(process.pid)
      rss = 0
      for pid in pids:
        try:
          for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
              rss += int(line.split()[1]) * 1024
        except OSError:
          pass
      rss_peak = max(rss_peak, rss)
      if gpu:
        query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        used = 0
        for line in query.stdout.splitlines():
          values = line.split(",")
          if len(values) == 2 and values[0].strip().isdigit() and int(values[0]) in pids:
            used += int(values[1].strip()) * 1048576
        gpu_peak = max(gpu_peak, used)
      samples += 1
      time.sleep(.9)
  record.update(status="complete" if process.returncode == 0 else "failed", returncode=process.returncode,
      seconds=time.perf_counter() - started, sampled_peak_rss_bytes=rss_peak,
      sampled_peak_gpu_bytes=gpu_peak if gpu else None, samples=samples)
  save(metadata, record)
  print("FINISH", name, record["status"], round(record["seconds"], 2), "s", flush=True)
  if process.returncode:
    raise RuntimeError(f"{name} failed; see {folder / (name + '.log')}")


def profiled_cache(args):
  from projection.common import write_json, checked_device
  started = time.perf_counter()
  if args.kind in ("clip", "imagebind"):
    checked_device(args.device)
    import torch
    from projection.cache import cache_images
    from projection.config import resolve_config, model_path
    from projection.encoders import create_encoder
    torch.set_num_threads(4)
    # create_encoder's check also verifies no OTHER GPU process is active.
    torch.cuda.set_device(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    config_file = REPO / "projection/configs/raw.json"
    config = resolve_config(config_file)
    encoder = create_encoder(args.kind, model_path(config, args.kind, config_file), args.device)
    torch.cuda.synchronize(args.device)
    load_seconds = time.perf_counter() - started
    class Profiled:
      metadata = encoder.metadata
      count = 0
      def encode(self, paths):
        values = encoder.encode(paths)
        self.count += len(paths)
        if self.count % 256 == 0:
          print("images", self.count, flush=True)
        return values
    cache_start = time.perf_counter()
    manifest = cache_images(args.csv, args.output_dir, Profiled(), batch_size=16 if args.kind == "clip" else 4)
    profile = {"model_load_seconds": load_seconds, "cache_seconds": time.perf_counter() - cache_start,
        "unique_features": len(manifest["entries"]), "dimension": encoder.metadata["dimension"],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device)}
  else:
    from projection.cache import cache_audio
    from magenta_rt import musiccoca
    loads, count = {}, [0]
    original_load = musiccoca._make_interpreter
    def measured_load(path, *a, **kw):
      stamp = time.perf_counter()
      value = original_load(path, *a, **kw)
      loads[Path(path).name] = time.perf_counter() - stamp
      return value
    original_embed = musiccoca.MusicCoCa.embed_batch_audio
    def measured_embed(self, *a, **kw):
      value = original_embed(self, *a, **kw)
      count[0] += 1
      if count[0] % 100 == 0:
        print("audio", count[0], flush=True)
      return value
    # Timing wrappers call original functions unchanged, only in this worker.
    musiccoca._make_interpreter = measured_load
    musiccoca.MusicCoCa.embed_batch_audio = measured_embed
    manifest = cache_audio(args.csv, args.output_dir, hop_seconds=10., pad_end=True, pooling="mean")
    profile = {"interpreter_load_seconds": loads, "cache_seconds": time.perf_counter() - started,
        "unique_features": len(manifest["entries"]),
        "windows": sum(e["windows_shape"][0] for e in manifest["entries"].values()), "dimension": 768}
  profile["total_worker_seconds"] = time.perf_counter() - started
  write_json(args.output_dir / "extraction_profile.json", profile)


def validate_caches(csv_path, image_dirs, audio_dir, destination):
  import numpy as np
  from projection.cache import paired_caches
  from projection.dataset import read_pairs, pairs_fingerprint
  expected = read_pairs(csv_path, require_files=True)
  expected_id = pairs_fingerprint(expected)
  report = {"counts": dict(Counter(p.split for p in expected)), "pairs_fingerprint": expected_id, "encoders": {}}
  for name, image_dir in image_dirs.items():
    image, audio = paired_caches(image_dir, audio_dir)
    if image.manifest["pairs_fingerprint"] != expected_id:
      raise ValueError("Cache pair/split fingerprint differs from the fixed CSV")
    x, y = [], []
    for pair in image.pairs:
      a, b = image.image(pair.pair_id), audio.audio(pair.pair_id)
      if a.shape != ((512 if name == "clip" else 1024),) or b.shape != (768,):
        raise ValueError("Cache feature dimension mismatch")
      if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite cache")
      if not np.isclose(np.linalg.norm(a), 1, atol=1e-5) or np.linalg.norm(b) < 1e-12:
        raise ValueError("Degenerate cache norm")
      if pair.split != "test":  # Integrity for Test above, distribution diagnosis on Train/Val only.
        x.append(a); y.append(b)
    x, y = np.stack(x), np.stack(y)
    def stats(v):
      norms = np.linalg.norm(v, axis=1)
      return {"shape": list(v.shape), "dtype": str(v.dtype), "minimum": float(v.min()), "maximum": float(v.max()),
          "norm_min": float(norms.min()), "norm_mean": float(norms.mean()), "norm_max": float(norms.max()),
          "dimension_variance_min": float(v.var(0).min()), "dimension_variance_mean": float(v.var(0).mean()),
          "dimension_variance_max": float(v.var(0).max())}
    if y.var(0).mean() < 1e-12 or x.var(0).mean() < 1e-12:
      raise ValueError("Constant source features")
    report["encoders"][name] = {"image": stats(x), "raw_teacher": stats(y),
        "image_cache_id": image.manifest["fingerprint"], "audio_cache_id": audio.manifest["fingerprint"]}
    # Verify raw window arrays and their pooling too, not only stored means.
    for entry in audio.manifest["entries"].values():
      windows = audio.array(entry["windows"], entry["sha256"]["windows"], entry["windows_shape"])
      mean = audio.array(entry["mean"], entry["sha256"]["mean"], (768,))
      if not np.allclose(windows.mean(0), mean, atol=1e-6, rtol=1e-6):
        raise ValueError("Raw teacher mean differs from windows")
  report["status"] = "passed"
  save(destination, report)


def validate_training(root, phase):
  import numpy as np
  import torch
  from projection.training import load_checkpoint
  report = {}
  for model in ("P-A1", "P-A2"):
    folder = root / phase / model
    summary, history = read(folder / "summary.json"), read(folder / "history.json")
    if summary["status"] != "complete" or summary["wandb_status"] != "offline_saved":
      raise ValueError("Training or W&B not complete")
    if any(not np.isfinite(value) for row in history for k, value in row.items() if k != "is_best"):
      raise ValueError("Nonfinite training history")
    best, last = load_checkpoint(folder / "best.pt"), load_checkpoint(folder / "last.pt")
    if best["epoch"] != min(history, key=lambda r: r["val_loss"])["epoch"]:
      raise ValueError("Best checkpoint not chosen by validation loss")
    if phase == "pilot":
      from projection.model import ProjectionMLP
      torch.manual_seed(best["config"]["training"]["seed"])
      initial = ProjectionMLP(**best["model_config"]).state_dict()
      if all(torch.equal(initial[k], last["state_dict"][k]) for k in initial):
        raise ValueError("Optimizer did not update weights")
    report[model] = {"summary": summary, "first_train_loss": history[0]["train_loss"],
        "last_train_loss": history[-1]["train_loss"], "epoch_seconds": [r["seconds"] for r in history],
        "early_stopped": summary["last_epoch"] < best["config"]["training"]["epochs"]}
  save(root / phase / "training_validation.json", report)


def cache_steps(root, phase, csv):
  def images():
    for name in ("clip", "imagebind"):
      step(root, phase + "_cache_" + name, PROJ,
          [__file__, "worker-cache", "--kind", name, "--csv", csv,
           "--output-dir", root / phase / (name + "_cache"), "--device", "cuda:0"], True)
  if phase == "full":
    with ThreadPoolExecutor(max_workers=2) as pool:
      image_job = pool.submit(images)
      audio_job = pool.submit(step, root, "full_cache_audio_parallel", MRT,
          [str(REPO / "scripts/cache_art2mus_audio_parallel.py"), "--csv", csv,
           "--output-dir", root / phase / "audio_cache", "--work-dir", root / phase / "audio_shards",
           "--workers", min(16, os.cpu_count() or 1)])
      image_job.result()
      audio_job.result()
  else:
    images()
    step(root, phase + "_cache_audio", MRT,
        [__file__, "worker-cache", "--kind", "audio", "--csv", csv,
         "--output-dir", root / phase / "audio_cache", "--device", "cuda:0"])
  validate_caches(csv, {n: root / phase / (n + "_cache") for n in ("clip", "imagebind")},
                  root / phase / "audio_cache", root / phase / "cache_validation.json")


def train_steps(root, phase):
  for model, encoder in (("P-A1", "clip"), ("P-A2", "imagebind")):
    step(root, phase + "_train_" + model, PROJ, ["-m", "projection", "train",
        "--image-cache", root / phase / (encoder + "_cache"), "--audio-cache", root / phase / "audio_cache",
        "--config", root / (phase + "_config.json"), "--device", "cpu",
        "--wandb-name", phase + "_" + model, "--output-dir", root / phase / model])
  validate_training(root, phase)


def evaluate_steps(root, phase, split):
  for model, encoder in (("P-A1", "clip"), ("P-A2", "imagebind")):
    directory = root / phase / (model + "_" + split)
    step(root, phase + "_" + model + "_" + split, PROJ, ["-m", "projection", "evaluate",
        "--checkpoint", root / phase / model / "best.pt", "--image-cache", root / phase / (encoder + "_cache"),
        "--audio-cache", root / phase / "audio_cache", "--split", split, "--device", "cpu", "--output-dir", directory])
    step(root, phase + "_" + model + "_" + split + "_rvq", MRT,
        ["-m", "projection", "rvq", "--input-dir", directory, "--output-dir", str(directory) + "_rvq"])


def orchestrate(root, phase):
  from projection.common import sha256
  from projection.config import resolve_config, model_path
  from projection.data_preparation import pilot
  from projection.dataset import read_pairs
  root = root.resolve()
  root.mkdir(parents=True, exist_ok=True)
  if sha256(CSV) != CSV_SHA:
    raise ValueError("Fixed CSV changed; refusing to resplit/relabel")
  pairs = read_pairs(CSV, require_files=True)
  if Counter(p.split for p in pairs) != {"train": 7997, "val": 1000, "test": 1000}:
    raise ValueError("Unexpected Art2Mus fixed split")
  for name in ("pilot", "full"):
    (root / name).mkdir(exist_ok=True)
    config = resolve_config(REPO / "projection/configs/raw.json", overrides={
        "projection": {"hidden_dim": 64 if name == "pilot" else 1024},
        "training": {"epochs": 5 if name == "pilot" else 50, "batch_size": 16 if name == "pilot" else 64,
                     "patience": 0 if name == "pilot" else 10, "num_threads": 4},
        "wandb": {"enabled": True, "mode": "offline", "log_model": False,
                  "group": root.name, "tags": ["Art2Mus", name, "seed42"]}})
    for model_name in ("clip", "imagebind"):
      config["models"][model_name] = str(model_path(config, model_name, REPO / "projection/configs/raw.json"))
    file = root / (name + "_config.json")
    if file.exists() and read(file) != config:
      raise ValueError("Existing experiment configuration differs")
    if not file.exists():
      save(file, config)
  if phase == "pilot":
    pilot_csv = root / "pilot/csv/pairs.csv"
    if not pilot_csv.exists():
      pilot(CSV, pilot_csv.parent, 64, 16, 42)
    if Counter(p.split for p in read_pairs(pilot_csv)) != {"train": 64, "val": 16}:
      raise ValueError("Pilot includes wrong labels or Test")
    cache_steps(root, "pilot", pilot_csv)
    train_steps(root, "pilot")
    evaluate_steps(root, "pilot", "val")
    save(root / "pilot/passed.json", {"status": "passed", "fixed_csv_sha256": CSV_SHA,
        "criteria": "cache integrity, finite loss, parameter update, best checkpoint, validation inference and real RVQ"})
  elif phase == "cache":
    if read(root / "pilot/passed.json")["status"] != "passed":
      raise ValueError("Pilot gate not passed")
    cache_steps(root, "full", CSV)
    save(root / "full/cache_passed.json", {"status": "passed", "fixed_csv_sha256": CSV_SHA,
        "training_started": False})
  else:
    raise ValueError("Only pilot/cache preparation is supported; main training is user-run")


def main():
  global RETRY_FAILED
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("phase", choices=("pilot", "cache", "worker-cache"))
  parser.add_argument("--run-dir", type=Path)
  parser.add_argument("--kind", choices=("clip", "imagebind", "audio"))
  parser.add_argument("--csv", type=Path)
  parser.add_argument("--output-dir", type=Path)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--retry-failed", action="store_true")
  args = parser.parse_args()
  RETRY_FAILED = args.retry_failed
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  if args.phase == "worker-cache":
    if args.kind is None or args.csv is None or args.output_dir is None:
      parser.error("worker-cache requires --kind, --csv, --output-dir")
    profiled_cache(args)
  else:
    if args.run_dir is None:
      parser.error("--run-dir is required")
    orchestrate(args.run_dir, args.phase)


if __name__ == "__main__":
  main()
