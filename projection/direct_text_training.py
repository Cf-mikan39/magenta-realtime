"""Text-only checkpoint/trainer. Reuses the existing MLP, loss and epoch loop.

The Audio loader and Audio checkpoint validation remain unchanged.
"""

from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import resolve_config
from .model import ProjectionMLP
from .training import epoch_metrics, save_checkpoint, monitor_call
from .tracking import WandbTracker, public_contract
from .common import checked_device
from .direct_text_data import SCHEMA, SPACE, POLICY, read, save, identity, digest, table, array
from .direct_text_cache import open_cache, valid_vectors
from .direct_text_metrics import embedding_metrics, retrieval, prototype


def text_config(path):
  cfg = read(path)
  if (cfg.get("schema") != SCHEMA or cfg.get("output_space") != SPACE or
      cfg.get("teacher") != POLICY or cfg.get("image_encoder") not in ("clip", "imagebind")):
    raise ValueError("Explicit Raw Text configuration required")
  allowed = {"schema", "output_space", "teacher", "image_encoder", "models", "projection",
             "loss", "training", "wandb", "target_normalization", "training_output_normalization"}
  if set(cfg) - allowed:
    raise ValueError("Unknown Text config keys")
  core = resolve_config(overrides={k: v for k, v in cfg.items() if k not in ("schema", "output_space", "teacher")})
  if (core["target_normalization"] != "raw" or core["training_output_normalization"] != "none" or
      core["contrastive"]["weight"] != 0 or core["wandb"]["log_model"]):
    raise ValueError("Phase 1 requires Raw Text/no output norm/no contrastive; W&B model artifact unsupported (metrics only)")
  return cfg, core


def load_text_checkpoint(path):
  cp = torch.load(str(path), map_location="cpu", weights_only=True)
  if (cp.get("schema") != SCHEMA or cp.get("output_space") != SPACE or
      cp.get("text_contract", {}).get("space") != SPACE or
      cp.get("text_contract", {}).get("use_mapper") is not False or
      cp.get("config", {}).get("training_output_normalization") != "none"):
    raise ValueError("Not a MusicCoCa Raw Text checkpoint; Audio/unit/unknown checkpoints rejected")
  return cp


class TextPredictor:
  def __init__(self, checkpoint, device="cpu"):
    checked_device(device)
    self.cp = load_text_checkpoint(checkpoint)
    self.device = device
    self.model = ProjectionMLP(**self.cp["model_config"])
    self.model.load_state_dict(self.cp["state_dict"], strict=True)
    self.model.eval().requires_grad_(False).to(device)

  def predict(self, features):
    x = np.asarray(features)
    valid_vectors(x, len(x), self.cp["model_config"]["input_dim"])
    with torch.inference_mode():
      result = self.model(torch.from_numpy(x.copy()).to(self.device)).cpu().float().numpy()
    if not np.all(np.isfinite(result)):
      raise ValueError("Nonfinite Text prediction")
    return result


def train_text(dataset, cache_root, output, config_file, device="cuda"):
  checked_device(device)
  cfg, core = text_config(config_file)
  name = cfg["image_encoder"]
  x, xm = open_cache(Path(cache_root) / name, dataset, name)
  y, ym = open_cache(Path(cache_root) / "text", dataset, "text")
  train = np.array([r["split"] == "train" for r in dataset["rows"]])
  val = np.array([r["split"] == "val" for r in dataset["rows"]])
  if not train.any() or not val.any():
    raise ValueError("Train and Val required")
  settings = core["training"]
  import os
  os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
  torch.set_num_threads(settings["num_threads"])
  random.seed(settings["seed"]); np.random.seed(settings["seed"]); torch.manual_seed(settings["seed"])
  torch.use_deterministic_algorithms(True)
  model_config = {"input_dim": x.shape[1], **core["projection"]}
  model = ProjectionMLP(**model_config).to(device)
  if settings["optimizer"] != "adamw":
    raise ValueError("Initial Phase 1 uses AdamW")
  optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
  td = TensorDataset(torch.from_numpy(x[train].copy()), torch.from_numpy(y[train].copy()))
  vd = TensorDataset(torch.from_numpy(x[val].copy()), torch.from_numpy(y[val].copy()))
  vl = DataLoader(vd, batch_size=settings["batch_size"], shuffle=False,
                  generator=torch.Generator().manual_seed(settings["seed"]))
  root = Path(output); root.mkdir(parents=True, exist_ok=False); (root / "checkpoints").mkdir()
  save(root / "config.json", cfg)
  contracts = {"image": xm["fingerprint"], "text": ym["fingerprint"]}
  mean = y[train].astype(np.float64).mean(0).astype(np.float32)
  save(root / "provenance.json", {"schema": SCHEMA, "output_space": SPACE,
      "dataset_fingerprint": dataset["fingerprint"], "cache_ids": contracts,
      "image_contract": xm["contract"], "text_contract": ym["contract"],
      "device": device, "torch_version": str(torch.__version__), "numpy_version": np.__version__})
  save(root / "initial_validation.json", epoch_metrics(model, vl, core, device))
  run_cfg = {"output_space": SPACE, "image_encoder": name, "target_normalization": "raw",
             "dataset": {"name": "MUSE-VA", "fingerprint": dataset["fingerprint"],
                         "counts": {"train": int(train.sum()), "val": int(val.sum())}},
             "image_model": public_contract(xm["contract"]), "text_model": ym["contract"],
             "projection": model_config, "loss": core["loss"], "training": settings}
  run_cfg["training_signature"] = identity(run_cfg)
  tracker = monitor_call(WandbTracker, device, root, core["wandb"], run_cfg)
  history, best, best_epoch, bad, best_state = [], float("inf"), 0, 0, None
  completed = False
  try:
    for epoch in range(1, settings["epochs"] + 1):
      start = time.perf_counter()
      tl = DataLoader(td, batch_size=settings["batch_size"], shuffle=True,
                      generator=torch.Generator().manual_seed(settings["seed"] + epoch))
      a = epoch_metrics(model, tl, core, device, optimizer)
      b = epoch_metrics(model, vl, core, device)
      for metrics in (a, b):
        metrics["reference_loss"] = metrics["mse"] + .1 * metrics["cosine_loss"]
      improved = b["loss"] < best
      if improved:
        best, best_epoch, bad = b["loss"], epoch, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
      else:
        bad += 1
      row = {"epoch": epoch, "seconds": time.perf_counter() - start, "is_best": improved,
             "learning_rate": settings["learning_rate"],
             **{"train_" + k: v for k, v in a.items()}, **{"val_" + k: v for k, v in b.items()}}
      history.append(row)
      print(f"{name}: epoch={epoch} train={a['loss']:.6f} val={b['loss']:.6f} best_epoch={best_epoch}", flush=True)
      save(root / f"checkpoints/epoch_{epoch:04d}_metrics.json", row)
      monitor_call(tracker.epoch, device, row, best, best_epoch)
      cp = {"schema": SCHEMA, "output_space": SPACE, "kind": "inference", "config": core,
            "model_config": model_config, "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "epoch": epoch, "best_epoch": best_epoch, "best_val_loss": best,
            "train_mean": torch.from_numpy(mean.copy()), "image_contract": xm["contract"],
            "text_contract": ym["contract"], "cache_ids": contracts,
            "dataset_fingerprint": dataset["fingerprint"], "synthetic_dataset": True}
      save_checkpoint(root / f"checkpoints/epoch_{epoch:04d}.pt", cp)
      if settings["patience"] and bad >= settings["patience"]:
        break
    save_checkpoint(root / "last.pt", cp)
    cp.update(state_dict=best_state, epoch=best_epoch)
    save_checkpoint(root / "best.pt", cp)
    save(root / "history.json", history); table(root / "history.csv", history)
    completed = True
  finally:
    monitor_call(tracker.finish, device, failed=not completed)
  save(root / "summary.json", {"status": "complete", "output_space": SPACE,
      "best_epoch": best_epoch, "last_epoch": epoch, "best_val_loss": best,
      "selection": "own Validation weighted Loss; no Test", "scheduler": "none",
      "wandb": tracker.snapshot()})


def evaluate_text(dataset, caches, training_root, output, device="cpu"):
  root = Path(output); root.mkdir(parents=True, exist_ok=False)
  teachers, tm = open_cache(Path(caches) / "text", dataset, "text")
  rows = dataset["rows"]
  train_idx = np.flatnonzero([r["split"] == "train" for r in rows])
  mean = teachers[train_idx].astype(np.float64).mean(0).astype(np.float32)
  result = {"schema": SCHEMA, "output_space": SPACE, "dataset_fingerprint": dataset["fingerprint"],
            "text_cache_fingerprint": tm["fingerprint"], "text_contract": tm["contract"],
            "checkpoints": {}, "splits": {}}
  for split in ("train", "val"):
    idx = np.flatnonzero([r["split"] == split for r in rows])
    sr = [rows[i] for i in idx]
    target = teachers[idx]
    conditions = {"oracle": target, "mean_text": np.repeat(mean[None], len(idx), axis=0)}
    for name in ("clip", "imagebind"):
      x, xm = open_cache(Path(caches) / name, dataset, name)
      predictor = TextPredictor(Path(training_root) / name / "best.pt", device)
      if (predictor.cp["cache_ids"] != {"image": xm["fingerprint"], "text": tm["fingerprint"]} or
          predictor.cp["dataset_fingerprint"] != dataset["fingerprint"]):
        raise ValueError("Checkpoint and evaluation cache contracts differ")
      result["checkpoints"][name] = {"path": str(Path(training_root) / name / "best.pt"),
          "sha256": digest(Path(training_root) / name / "best.pt"), "epoch": predictor.cp["epoch"],
          "image_contract": xm["contract"], "config": predictor.cp["config"]}
      features = x[idx]
      conditions[name] = np.concatenate([predictor.predict(features[i:i + 64]) for i in range(0, len(idx), 64)])
      conditions[name + "_prototype"], chosen = prototype(x[train_idx], teachers[train_idx],
          [rows[i] for i in train_idx], features, sr)
      table(root / f"{split}_{name}_prototype_choices.csv", chosen)
    metrics = {}
    for name, values in conditions.items():
      file = root / f"{split}_{name}__{SPACE}.npy"
      array(file, values.astype(np.float32))
      rr = retrieval(values, target, sr)
      table(root / f"{split}_{name}_retrieval_rows.csv", rr.pop("rows"))
      metrics[name] = {"embedding": embedding_metrics(values, target, mean), "retrieval": rr,
                       "array": file.name, "array_sha256": digest(file), "space": SPACE, "normalization": "none"}
    save(root / f"{split}_rows.json", sr)
    result["splits"][split] = metrics
  save(root / "text_metrics.json", result)
  return result
