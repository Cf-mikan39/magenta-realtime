"""AGENTS17: MUSE-VA T1 Direct-Text. Real operations require explicit --run.

No arguments / --dry-run: local metadata, Tokenizer, SHA and dependency checks.
GPU workers run in separate processes in a fixed sequential order.
"""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from projection.direct_text_data import SCHEMA, SPACE, POLICY, read, save, digest, identity, audit, load_dataset

DEFAULT = ROOT / "projection/configs/direct_text/museva_phase1.json"
STAGES = ["text_cache", "clip_cache", "imagebind_cache", "train_clip", "train_imagebind",
          "text_evaluation", "mapper_evaluation", "latency", "plots", "report"]


def resolve(path):
  p = Path(path).expanduser()
  return (ROOT / p).resolve() if not p.is_absolute() else p.resolve()


def executable(path):
  # Resolving a venv's python symlink would discard its site-packages context.
  p = Path(path).expanduser()
  return Path(os.path.abspath(str(ROOT / p if not p.is_absolute() else p)))


def config(path):
  c = read(path)
  allowed = {"schema", "dataset_root", "expected_counts", "output", "report", "cache_root", "python",
             "configs", "models", "expected_sha256", "image_device", "training_device", "evaluation_device",
             "cache_batch_size", "mapper_seed", "mapper_output", "shuffle_seed", "latency_repeats",
             "latency_timeout_seconds", "verify_image_pixels"}
  if set(c) != allowed or c["schema"] != SCHEMA or c["mapper_seed"] != 0 or c["mapper_output"] != "unit":
    raise ValueError("Unexpected Phase 1 config keys/schema or Mapper policy")
  for k in ("cache_batch_size", "latency_repeats", "latency_timeout_seconds"):
    if type(c[k]) is not int or c[k] < 1:
      raise ValueError(f"{k} must be positive integer")
  if type(c["shuffle_seed"]) is not int or not 0 <= c["shuffle_seed"] < 2**32:
    raise ValueError("Invalid shuffle seed")
  if type(c["verify_image_pixels"]) is not bool:
    raise ValueError("verify_image_pixels must be bool")
  for key in ("image_device", "training_device", "evaluation_device"):
    if c[key] != "cpu" and c[key] != "cuda" and not (isinstance(c[key], str) and c[key].startswith("cuda:")):
      raise ValueError("Device must be cpu/cuda/cuda:N")
  if set(c["configs"]) != {"clip", "imagebind"}:
    raise ValueError("Exactly two model configs required")
  for name in ("clip", "imagebind"):
    m = read(resolve(c["configs"][name]))
    if (m.get("schema") != SCHEMA or m.get("teacher") != POLICY or m.get("output_space") != SPACE or
        m.get("image_encoder") != name or m.get("target_normalization") != "raw" or
        m.get("training_output_normalization") != "none"):
      raise ValueError("Initial experiment must use T1/full Raw Text, correctly named encoder")
  return c


def dependency_info(packages):
  result = {"python": sys.version, "executable": sys.executable, "packages": {}}
  for module, package in packages:
    if importlib.util.find_spec(module) is None:
      raise RuntimeError(f"Missing {package} in {sys.executable}")
    try:
      result["packages"][package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
      result["packages"][package] = "installed; metadata not found"
  return result


def inspect_environment(role, c):
  if role == "projection":
    from projection.direct_text_training import text_config
    for file in c["configs"].values():
      text_config(resolve(file))
    packages = [("torch", "torch"), ("transformers", "transformers"), ("PIL", "Pillow"),
                ("imagebind", "imagebind"), ("torchvision", "torchvision"), ("timm", "timm")]
    if any(read(resolve(p))["wandb"]["enabled"] for p in c["configs"].values()):
      packages.append(("wandb", "wandb"))
  elif role == "plot":
    packages = [("matplotlib", "matplotlib")]
  else:
    packages = [("ai_edge_litert", "ai-edge-litert"), ("sentencepiece", "sentencepiece"),
                ("PIL", "Pillow"), ("librosa", "librosa"), ("resampy", "resampy"), ("soundfile", "soundfile")]
  return dependency_info([("numpy", "numpy"), *packages])


def preflight(c, output_reserved=False):
  output, report = resolve(c["output"]), resolve(c["report"])
  if (output.exists() and not output_reserved) or report.exists():
    raise FileExistsError("Choose NEW output AND report paths; never overwrite existing runs")
  resources = resolve(c["models"]["musiccoca"])
  assets = {}
  for name in ("text_encoder.tflite", "mapper.tflite", "pretrained_vector_quantizer.tflite", "spm.model"):
    path = resources / name
    if not path.is_file():
      raise FileNotFoundError(path)
    checksum = digest(path)
    if name != "spm.model" and c["expected_sha256"].get(name) != checksum:
      raise ValueError(f"Official model SHA mismatch: {name}")
    assets[name] = {"path": str(path), "sha256": checksum}
  weights = {}
  for name in ("clip", "imagebind"):
    p = resolve(c["models"][name])
    if not p.exists():
      raise FileNotFoundError(p)
    files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file() and x.suffix in (".json", ".bin", ".safetensors"))
    if not files or (name == "clip" and not (p / "preprocessor_config.json").is_file()):
      raise ValueError("Missing local image model resources")
    weights[name] = [{"file": str(x), "sha256": digest(x)} for x in files]
  env = {}
  for role, python_path in c["python"].items():
    python = executable(python_path)
    if not python.is_file() or not os.access(python, os.X_OK):
      raise FileNotFoundError(python)
    proc = subprocess.run([str(python), "-B", str(Path(__file__).resolve()), "--config", str(DEFAULT),
                           "--inspect-env", role, "--environment-config-json", json.dumps(c)],
                          capture_output=True, text=True, timeout=90)
    if proc.returncode:
      raise RuntimeError(f"{role} environment preflight failed: {proc.stderr}")
    env[role] = json.loads(proc.stdout)
  import sentencepiece
  tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(resources / "spm.model"))
  dataset, analysis = audit(resolve(c["dataset_root"]), tokenizer, c["expected_counts"], c["verify_image_pixels"])
  # Existing caches are never silently trusted; workers check full contract/NPY SHA.
  cached = {}
  if c["cache_root"]:
    cache = resolve(c["cache_root"])
    for name in ("text", "clip", "imagebind"):
      p = cache / name
      if p.exists():
        m = read(p / "manifest.json")
        if (m.get("schema") != SCHEMA or m.get("dataset_fingerprint") != dataset["fingerprint"] or
            m.get("status") != "complete" or m.get("kind") != name):
          raise ValueError("External cache is incomplete or belongs to a different dataset")
        cached[name] = m["fingerprint"]
  return dataset, analysis, {"status": "passed", "assets": assets, "image_weights": weights,
      "environments": env, "dataset_fingerprint": dataset["fingerprint"],
      "existing_cache_ids": cached, "real_inference_started": False, "training_started": False}


def worker(stage, c, config_file):
  from projection import direct_text_runtime as rt
  root = resolve(c["output"])
  dataset = load_dataset(root / "dataset_audit/dataset.json")
  caches = resolve(c["cache_root"]) if c["cache_root"] else root / "caches"
  resources = resolve(c["models"]["musiccoca"])
  if stage == "text_cache":
    rt.text_cache(dataset, caches, resources, c["cache_batch_size"])
  elif stage in ("clip_cache", "imagebind_cache"):
    name = stage.removesuffix("_cache") if hasattr(stage, "removesuffix") else stage[:-6]
    rt.image_cache(dataset, caches, name, resolve(c["models"][name]), c["image_device"], c["cache_batch_size"])
  elif stage.startswith("train_"):
    from projection.direct_text_training import train_text
    name = stage[6:]
    train_text(dataset, caches, root / name, resolve(c["configs"][name]), c["training_device"])
  elif stage == "text_evaluation":
    from projection.direct_text_training import evaluate_text
    evaluate_text(dataset, caches, root, root / "evaluation/text", c["evaluation_device"])
  elif stage == "mapper_evaluation":
    rt.mapped_evaluation(dataset, root / "evaluation/text", root / "evaluation/mapper", resources, c["shuffle_seed"])
  elif stage == "latency":
    rt.latency(c, dataset, root, resources, executable(c["python"]["mrt2"]), Path(__file__).resolve(),
               {n: resolve(c["models"][n]) for n in ("clip", "imagebind")}, config_file)
  elif stage in ("plots", "report"):
    from scripts.museva_direct_text_report import plots, report
    (plots(root) if stage == "plots" else report(root, resolve(c["report"])))
  else:
    raise ValueError("Unknown worker stage")


def stage_complete(stage, c):
  root = resolve(c["output"])
  caches = resolve(c["cache_root"]) if c["cache_root"] else root / "caches"
  if stage.endswith("_cache"):
    name = stage[:-6]
    marker = read(caches / name / "manifest.json")
    if marker.get("status") != "complete" or marker.get("schema") != SCHEMA:
      raise ValueError("Worker returned without a complete cache")
  elif stage.startswith("train_"):
    name = stage[6:]
    if read(root / name / "summary.json").get("status") != "complete" or not (root / name / "best.pt").is_file():
      raise ValueError("Worker returned without completed training")
  else:
    files = {"text_evaluation": "evaluation/text/text_metrics.json",
             "mapper_evaluation": "evaluation/mapper/mapper_metrics.json", "latency": "evaluation/latency.json",
             "plots": "comparison/latency.png", "report": "comparison/comparison.json"}
    if not (root / files[stage]).is_file() or (stage == "report" and not resolve(c["report"]).is_file()):
      raise ValueError("Worker returned without required completed artifacts")


def run_all(c, config_file, runner=subprocess.run):
  root, report = resolve(c["output"]), resolve(c["report"])
  if root.exists() or report.exists():
    raise FileExistsError("Output/report already exists; use fresh paths")
  root.mkdir(parents=True, exist_ok=False); (root / "logs").mkdir()
  status, active = {}, "preflight"
  try:
    dataset, analysis, pf = preflight(c, output_reserved=True)
    save(root / "preflight.json", pf)
    (root / "dataset_audit").mkdir()
    save(root / "dataset_audit/dataset.json", dataset); save(root / "dataset_audit/audit.json", analysis)
    frozen = json.loads(json.dumps(c))
    frozen["models"] = {k: str(resolve(v)) for k, v in c["models"].items()}
    frozen["python"] = {k: str(executable(v)) for k, v in c["python"].items()}
    for name, file in c["configs"].items():
      frozen["configs"][name] = str(root / f"resolved_{name}.json")
      save(root / f"resolved_{name}.json", read(resolve(file)))
    frozen["output"], frozen["report"] = str(root), str(report)
    if c["cache_root"]:
      frozen["cache_root"] = str(resolve(c["cache_root"]))
    save(root / "run_config.json", frozen)
    def git(*args):
      p = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
      return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    sources = sorted([*ROOT.glob('projection/direct_text_*.py'), ROOT / 'scripts/museva_direct_text_phase1.py',
                      ROOT / 'scripts/museva_direct_text_report.py', ROOT / 'projection/model.py', ROOT / 'projection/training.py',
                      ROOT / 'projection/encoders.py', ROOT / 'magenta_rt/musiccoca.py'])
    save(root / "environment.json", {"task": "AGENTS17", "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git("rev-parse", "HEAD"), "working_tree": git("status", "--porcelain=v1"),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources}, "config_sha256": digest(root / "run_config.json"),
        "preflight": pf, "teacher_policy": POLICY, "output_space": SPACE,
        "scope": "No MRT2/audio generation; no Test evaluation; GPU stages sequential"})
    for stage in STAGES:
      active = stage
      role = "projection" if stage in ("clip_cache", "imagebind_cache", "train_clip", "train_imagebind", "text_evaluation", "latency") else "plot" if stage == "plots" else "mrt2"
      command = [str(executable(c["python"][role])), "-B", str(Path(__file__).resolve()),
                 "--run", "--config", str(root / "run_config.json"), "--stage", stage]
      print(f"[{stage}]", flush=True)
      with (root / f"logs/{stage}.log").open("x") as log:
        result = runner(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
      if result.returncode == 0:
        stage_complete(stage, frozen)
      status[stage] = {"exit_code": result.returncode, "status": "complete" if result.returncode == 0 else "failed"}
      save(root / f"logs/{stage}_status.json", status[stage])
      if result.returncode:
        raise RuntimeError(f"Stage {stage} failed; see logs/{stage}.log")
    summary = {"status": "complete", "stages": status, "report": str(report)}
  except Exception as exc:
    error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    (root / "logs/failure.log").write_text(error["traceback"], encoding="utf-8")
    for stage in STAGES:
      if stage not in status:
        status[stage] = {"status": "failed" if stage == active else "not_run"}
    summary = {"status": "failed", "failed_stage": active, "error": error, "stages": status}
  summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
  save(root / "pipeline_summary.json", summary)
  print(json.dumps(summary, ensure_ascii=False))
  return 0 if summary["status"] == "complete" else 1


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  mode = p.add_mutually_exclusive_group()
  mode.add_argument("--run", action="store_true"); mode.add_argument("--dry-run", action="store_true")
  p.add_argument("--config", type=Path, default=DEFAULT)
  p.add_argument("--output"); p.add_argument("--report"); p.add_argument("--cache-root")
  p.add_argument("--audit-output", type=Path, help="Optional NEW static-audit output, no model inference")
  p.add_argument("--stage", choices=STAGES, help=argparse.SUPPRESS)
  p.add_argument("--mapper-server", action="store_true", help=argparse.SUPPRESS)
  p.add_argument("--inspect-env", choices=("mrt2", "projection", "plot"), help=argparse.SUPPRESS)
  p.add_argument("--environment-config-json", help=argparse.SUPPRESS)
  args = p.parse_args(argv)
  if args.run:
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
  c = config(args.config) if not args.environment_config_json else json.loads(args.environment_config_json)
  for key in ("output", "report", "cache_root"):
    value = getattr(args, key)
    if value:
      c[key] = value
  if args.inspect_env:
    print(json.dumps(inspect_environment(args.inspect_env, c)))
    return 0
  if (args.stage or args.mapper_server) and not args.run:
    p.error("Internal real-model workers also require explicit --run")
  if args.run:
    if args.mapper_server:
      from projection.direct_text_runtime import mapper_server
      mapper_server(resolve(c["models"]["musiccoca"]))
      return 0
    if args.stage:
      worker(args.stage, c, args.config.resolve())
      return 0
    return run_all(c, args.config)
  dataset, analysis, pf = preflight(c)
  if args.audit_output:
    output = args.audit_output.resolve(); output.mkdir(parents=True, exist_ok=False)
    save(output / "dataset.json", dataset); save(output / "audit.json", analysis); save(output / "preflight.json", pf)
  print(json.dumps({"mode": "dry-run", "real_inference_started": False, "training_started": False,
      "plan": ["preflight", "audit/T1 selection", *STAGES], "output": str(resolve(c["output"])),
      "report": str(resolve(c["report"])), "dataset_counts": {s: x["count"] for s, x in dataset["sources"].items()},
      "teacher_variant": "full", "space": SPACE, "status": pf["status"],
      "audit_output": str(args.audit_output) if args.audit_output else None,
      "teacher_text_stats": {s: v["text"] for s, v in analysis["splits"].items()}}, ensure_ascii=False, indent=2))
  return 0


if __name__ == "__main__":
  try:
    sys.exit(main())
  except Exception:
    traceback.print_exc(); sys.exit(1)
