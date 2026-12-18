"""User-run Art2Mus training/evaluation with editable JSON, measurements and resume."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts import art2mus_projection_experiment as runner
from projection.common import sha256
from projection.config import resolve_config, model_path
from projection.dataset import pairs_fingerprint, read_pairs
from projection.cache import paired_caches


def cache_ids(cache_root, selected):
  if sha256(runner.CSV) != runner.CSV_SHA:
    raise ValueError("Fixed CSV changed; refusing to train on a different split")
  expected = pairs_fingerprint(read_pairs(runner.CSV))
  result = {}
  for name in selected:
    image, audio = paired_caches(cache_root / (name + "_cache"), cache_root / "audio_cache")
    if image.manifest["pairs_fingerprint"] != expected or image.manifest["contract"]["name"] != name:
      raise ValueError("Cache encoder or fixed split differs")
    if Counter(p.split for p in image.pairs) != {"train": 7997, "val": 1000, "test": 1000}:
      raise ValueError("Unexpected cache counts")
    result[name] = {"image": image.manifest["fingerprint"], "audio": audio.manifest["fingerprint"]}
  return result


def run(args):
  config_file = args.config.resolve()
  root, caches = args.run_dir.resolve(), args.cache_root.resolve()
  selected = ["clip", "imagebind"] if args.model == "both" else [args.model]
  if args.resume is not None and len(selected) != 1:
    raise ValueError("--resume requires --model clip or --model imagebind")
  config = resolve_config(config_file)
  for name in ("clip", "imagebind", "musiccoca"):
    if config["models"][name] is not None:
      config["models"][name] = str(model_path(config, name, config_file))
  identifiers = cache_ids(caches, selected)
  plan_file = root / "plan.json"
  # A resume extends this list only by using a new destination; cache identities
  # and resolved config are saved before starting any training process.
  plan = {"fixed_csv_sha256": runner.CSV_SHA, "cache_root": str(caches), "config": config,
      "models": selected, "device": args.device, "cache_ids": identifiers,
      "resume": str(args.resume.resolve()) if args.resume else None}
  if plan_file.exists():
    previous = runner.read(plan_file)
    compatible = (previous["fixed_csv_sha256"] == plan["fixed_csv_sha256"] and
        previous["cache_root"] == plan["cache_root"] and previous["config"] == config and
        set(selected).issubset(previous["models"]) and
        all(previous["cache_ids"].get(n) == identifiers[n] for n in selected))
    if args.stage != "evaluate":
      compatible = compatible and previous["device"] == args.device and previous["resume"] == plan["resume"]
    if not compatible:
      raise ValueError("Existing run uses a different config/cache/model/device; choose a new --run-dir")
  if not args.dry_run:
    root.mkdir(parents=True, exist_ok=True)
    if not plan_file.exists():
      runner.save(plan_file, plan)
      runner.save(root / "config.json", config)
  def execute(name, python, argv, gpu=False):
    if args.dry_run:
      print(json.dumps([str(python), "-B", *map(str, argv)], ensure_ascii=False))
    else:
      runner.step(root, name, python, argv, gpu)
  if args.stage in ("train", "all"):
    for encoder in selected:
      model = "P-A1" if encoder == "clip" else "P-A2"
      prefix = config["wandb"]["name"] or root.name
      argv = ["-m", "projection", "train", "--image-cache", caches / (encoder + "_cache"),
          "--audio-cache", caches / "audio_cache", "--config", root / "config.json",
          "--image-encoder", encoder, "--device", args.device,
          "--wandb-name", prefix + "_" + model, "--output-dir", root / model]
      if args.resume:
        argv += ["--resume", args.resume.resolve()]
      execute("train_" + model, sys.executable, argv, args.device.startswith("cuda"))
  if args.stage in ("evaluate", "all"):
    splits = ("val", "test") if args.stage == "all" else (args.split,)
    for split in splits:
      for encoder in selected:
        model = "P-A1" if encoder == "clip" else "P-A2"
        checkpoint = root / model / "best.pt"
        output = root / (model + "_" + split)
        if split == "test" and not args.dry_run:
          validation = runner.read(root / (model + "_val") / "evaluation.json")
          digest = sha256(checkpoint)
          if validation["checkpoint_sha256"] != digest:
            raise ValueError("Test requires Validation evaluated with the same selected best checkpoint")
          lock_file = root / (model + "_selection_lock.json")
          lock = {"best_checkpoint_sha256": digest, "validation_evaluation_sha256":
                  sha256(root / (model + "_val") / "evaluation.json")}
          if lock_file.exists() and runner.read(lock_file) != lock:
            raise ValueError("Validation-selected checkpoint changed after selection lock")
          if not lock_file.exists():
            runner.save(lock_file, lock)
        execute(model + "_" + split, sys.executable, ["-m", "projection", "evaluate", "--checkpoint", checkpoint,
            "--image-cache", caches / (encoder + "_cache"), "--audio-cache", caches / "audio_cache",
            "--split", split, "--device", args.device, "--output-dir", output], args.device.startswith("cuda"))
        execute(model + "_" + split + "_rvq", runner.MRT,
            ["-m", "projection", "rvq", "--input-dir", output, "--output-dir", str(output) + "_rvq"])


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", type=Path, default=REPO / "projection/configs/art2mus_raw.json")
  parser.add_argument("--cache-root", type=Path, default=REPO / "outputs/projection/art2mus_20261109_v1/full")
  parser.add_argument("--run-dir", type=Path, default=REPO / "outputs/projection/art2mus_train_20261109_v1")
  parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="train",
      help="Default: training only. all also evaluates Validation, then final Test and RVQ")
  parser.add_argument("--model", choices=("both", "clip", "imagebind"), default="both")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--split", choices=("val", "test"), default="val")
  parser.add_argument("--resume", type=Path, help="last.pt or epoch_*.pt; select one model and a NEW run directory")
  parser.add_argument("--dry-run", action="store_true", help="Validate config/cache manifests and print commands; no output/training/network")
  parser.add_argument("--retry-failed", action="store_true", help="Explicit retry only if the failed stage has no partial output")
  args = parser.parse_args(argv)
  runner.RETRY_FAILED = args.retry_failed
  try:
    run(args)
  except (ValueError, OSError, RuntimeError) as exc:
    parser.exit(1, "error: " + str(exc) + "\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
