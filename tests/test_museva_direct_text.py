"""AGENTS17: artificial images/features/teachers, no pretrained inference/GPU."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import uuid

import numpy as np
from PIL import Image

from projection import direct_text_data as data
from projection.direct_text_cache import build_cache, open_cache
from projection import direct_text_metrics as metrics
from scripts import museva_direct_text_phase1 as cli


class Tokenizer:
  def EncodeAsIds(self, text):
    return [ord(c) for c in text]


def sample(index, group, split):
  sid = str(uuid.UUID(int=group)) + "__" + str(uuid.UUID(int=index + 1000))
  return {"id": sid, "image": {"path": f"{split}/image/{sid}.png"},
          "audio": {"path": "MUST-NOT-READ.wav"}, "genre": "Ambient",
          "lead_instruments": "['Piano']", "supporting_instruments": "['Guitar']",
          "tempo": 90, "key": "C Major", "emotion": "Calm", "valence": 7., "arousal": 3.,
          "music_tags": f"Ambient, Calm{group}, Piano, 90 BPM, C Major",
          "music_caption": "A calm piece with piano and gentle guitar.",
          "visual_caption": "A quiet green landscape.", "consistency_result": True,
          "_source": {"parquet": f"{split}-000.parquet", "row": index}}


class Fixture(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
    self.root = Path(self.temp.name)
    self.dsroot = self.root / "data"
    self.rows = {}
    for split, count, start in (("train", 6, 1), ("valid", 4, 21), ("test", 2, 41)):
      folder = self.dsroot / split; (folder / "image").mkdir(parents=True)
      self.rows[split] = []
      for i in range(count):
        row = sample(start + i, start + i // 2, split)
        Image.new("RGB", (4, 4), (start + i, 42, 17)).save(self.dsroot / row["image"]["path"])
        self.rows[split].append(row)
      self.write_rows(split)
    self.counts = {k: len(v) for k, v in self.rows.items()}

  def write_rows(self, split):
    (self.dsroot / split / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows[split]))

  def audited(self):
    return data.audit(self.dsroot, Tokenizer(), self.counts)


class DataTest(Fixture):
  def test_jsonl_and_json(self):
    self.assertEqual(len(data.metadata_rows(self.dsroot / "train/metadata.jsonl")), 6)
    file = self.root / "rows.json"; data.save(file, self.rows["train"])
    self.assertEqual(data.metadata_rows(file), self.rows["train"])

  def test_parquet_adapter_excludes_audio_and_image_bytes(self):
    pq = types.ModuleType("pyarrow.parquet")
    columns = ["id", "image_path", "music_tags", "audio", "image"]
    pq.ParquetFile = lambda _: types.SimpleNamespace(schema_arrow=types.SimpleNamespace(names=columns))
    def read_table(path, columns):
      self.assertNotIn("audio", columns); self.assertNotIn("image", columns)
      return types.SimpleNamespace(to_pylist=lambda: [{"id": "x", "image_path": "train/image/x.png", "music_tags": "calm"}])
    pq.read_table = read_table
    package = types.ModuleType("pyarrow"); package.parquet = pq
    with patch.dict(sys.modules, {"pyarrow": package, "pyarrow.parquet": pq}):
      self.assertEqual(data.metadata_rows(self.root / "x.parquet")[0]["image"]["path"], "train/image/x.png")

  def test_audit_counts_order_teacher_and_no_test_text(self):
    self.rows["test"][0]["music_tags"] = None
    self.write_rows("test")
    ds, report = self.audited()
    self.assertEqual(len(ds["rows"]), 10)
    self.assertEqual([r["split"] for r in ds["rows"]], ["train"] * 6 + ["val"] * 4)
    self.assertEqual(ds["rows"][0]["source_text"], self.rows["train"][0]["music_tags"])
    self.assertEqual(report["test_inventory_only"]["text_analyzed"], 0)
    self.assertEqual(report["test_inventory_only"]["images_decoded"], 0)
    self.assertEqual(report["annotation_group_cross_split"], 0)

  def test_unsafe_and_wrong_id_paths(self):
    row = self.rows["train"][0].copy()
    for path in ("../escape.png", "/tmp/a.png", self.rows["valid"][0]["image"]["path"]):
      row["image"] = {"path": path}
      with self.assertRaises(ValueError):
        data.image_path(self.dsroot, "train", row)

  def test_symlink_escape(self):
    row = self.rows["train"][0]
    path = self.dsroot / row["image"]["path"]
    outside = self.root / "outside.png"; Image.new("RGB", (2, 2)).save(outside)
    path.unlink(); path.symlink_to(outside)
    with self.assertRaises(ValueError):
      data.image_path(self.dsroot, "train", row)

  def test_missing_image(self):
    (self.dsroot / self.rows["train"][0]["image"]["path"]).unlink()
    with self.assertRaises(ValueError):
      self.audited()

  def test_group_cross_split_rejected(self):
    self.rows["valid"][0]["id"] = self.rows["train"][0]["id"]
    self.write_rows("valid")
    with self.assertRaises(ValueError):
      self.audited()

  def test_pixel_cross_split_rejected(self):
    src = self.dsroot / self.rows["train"][0]["image"]["path"]
    dst = self.dsroot / self.rows["valid"][0]["image"]["path"]
    dst.write_bytes(src.read_bytes())
    with self.assertRaisesRegex(ValueError, "Image content leakage"):
      self.audited()

  def test_empty_invalid_teacher(self):
    for text in (None, " ", "bad\x00text", "calm,,piano"):
      self.rows["train"][0]["music_tags"] = text; self.write_rows("train")
      with self.assertRaises(ValueError):
        self.audited()

  def test_reduced_rule_deterministic_order(self):
    row = {"music_tags": " Ambient, Calm, Soft Piano, 90 BPM, C Major, Dreamy "}
    reduced, removed = data.reduced_tags(row, ["piano"])
    self.assertEqual(reduced, "Ambient, Calm, Dreamy")
    self.assertEqual(removed, ["Soft Piano", "90 BPM", "C Major"])

  def test_space_policy_and_dataset_integrity(self):
    ds, _ = self.audited(); path = self.root / "dataset.json"; data.save(path, ds)
    self.assertEqual(data.load_dataset(path)["fingerprint"], ds["fingerprint"])
    ds["rows"][0]["split"] = "test"; ds["fingerprint"] = data.identity({k: v for k, v in ds.items() if k != "fingerprint"})
    path.write_text(json.dumps(ds))
    with self.assertRaises(ValueError):
      data.load_dataset(path)


def synthetic_cache(root, dataset, name, dim):
  contract = {"space": data.SPACE, "use_mapper": False, "teacher_policy": data.POLICY} if name == "text" else {"name": name, "dimension": dim}
  def encode(values):
    rows = []
    for value in values:
      seed = int(data.identity(value)[:8], 16)
      vector = np.random.RandomState(seed).normal(size=dim).astype(np.float32)
      rows.append(vector if name == "text" else vector / np.linalg.norm(vector))
    return np.stack(rows)
  return build_cache(root / name, dataset, name, contract, encode, 2)


class CacheMetricsTest(Fixture):
  def test_cache_768_and_image_dimensions_and_reuse(self):
    ds, _ = self.audited()
    for name, dim in (("text", 768), ("clip", 512), ("imagebind", 1024)):
      values, manifest = synthetic_cache(self.root, ds, name, dim)
      self.assertEqual(values.shape, (10, dim))
      with patch("numpy.load", wraps=np.load):
        reused, _ = build_cache(self.root / name, ds, name, manifest["contract"], lambda _: self.fail("cache inferred again"))
      np.testing.assert_array_equal(values, reused)
      if name == "text":
        self.assertGreater(np.linalg.norm(values[0]), 1)

  def test_cache_id_and_model_mismatch_rejected(self):
    ds, _ = self.audited(); _, manifest = synthetic_cache(self.root, ds, "text", 768)
    with self.assertRaises(ValueError):
      open_cache(self.root / "text", ds, "text", {"different": True})
    ds["rows"].reverse()
    with self.assertRaises(ValueError):
      open_cache(self.root / "text", ds, "text")

  def test_audio_cache_and_bad_shape_rejected(self):
    ds, _ = self.audited(); synthetic_cache(self.root, ds, "text", 768)
    path = self.root / "text/manifest.json"; m = data.read(path); m["space"] = "musiccoca_audio"
    path.write_text(json.dumps(m))
    with self.assertRaises(ValueError):
      open_cache(self.root / "text", ds, "text")
    from projection.direct_text_cache import valid_vectors
    for a in (np.ones((2, 767), np.float32), np.ones((2, 768), np.float64), np.zeros((2, 768), np.float32)):
      with self.assertRaises(ValueError):
        valid_vectors(a, 2, 768)

  def test_mean_metrics_and_center_exclusion(self):
    teachers = np.random.RandomState(1).normal(size=(5, 768)).astype(np.float32)
    mean = teachers.astype(np.float64).mean(0).astype(np.float32)
    baseline = np.repeat(mean[None], 5, axis=0)
    result = metrics.embedding_metrics(baseline, teachers, mean)
    self.assertEqual(result["centered_defined_count"], 0)
    self.assertIsNone(result["centered_cosine"])
    self.assertAlmostEqual(result["predicted_variance"], 0)
    exact = metrics.embedding_metrics(teachers, teachers, mean)
    self.assertEqual(exact["mse"], 0)
    self.assertAlmostEqual(exact["cosine"], 1)

  def test_multi_positive_unique_gallery_and_random(self):
    y = np.eye(3, 768, dtype=np.float32)
    rows = [{"id": str(i), "image_key": "a" if i < 2 else "b", "group_id": "a" if i < 2 else "b", "teacher_key": str(i)} for i in range(3)]
    p = y.copy(); p[0] = y[1]
    result = metrics.retrieval(p, y, rows)
    self.assertEqual(result["gallery_size"], 3)
    self.assertEqual(result["unique_image_queries"], 2)
    self.assertEqual(result["rows"][0]["positive_count"], 2)
    self.assertEqual(result["recall"]["1"], 1)
    self.assertAlmostEqual(result["random_expected_recall"]["1"], .5)
    rows[1]["teacher_key"] = "0"; y[1] = y[0]
    self.assertEqual(metrics.retrieval(y, y, rows)["gallery_size"], 2)

  def test_shuffle_avoids_same_group_and_is_reproducible(self):
    ds, _ = self.audited(); rows = ds["rows"]
    a = metrics.shuffled_indices(rows); b = metrics.shuffled_indices(rows)
    np.testing.assert_array_equal(a, b)
    self.assertEqual(set(a), set(range(len(rows))))
    self.assertTrue(all(rows[i]["group_id"] != rows[j]["group_id"] for i, j in enumerate(a)))

  def test_prototype_uses_train_images_and_excludes_group(self):
    ds, _ = self.audited(); rows = ds["rows"][:6]
    x = np.eye(6, 512, dtype=np.float32); y = np.ones((6, 768), np.float32)
    values, picked = metrics.prototype(x, y, rows, x, rows)
    for row, selected in zip(rows, picked):
      candidate = next(r for r in rows if r["id"] == selected["train_candidate_id"])
      self.assertNotEqual(row["group_id"], candidate["group_id"])

  def test_mapper_seed_unit_and_rvq_metrics(self):
    class Model:
      def map_text_embeddings(self, x, seed, normalize, input_space):
        self_case.assertEqual(seed, 0); self_case.assertFalse(normalize); self_case.assertEqual(input_space, data.SPACE)
        return x * np.float32(2)
      def tokenize(self, x):
        self_case.assertTrue(np.allclose(np.linalg.norm(x, axis=1), 1))
        return np.tile(np.arange(12, dtype=np.int32), (len(x), 1))
    self_case = self
    y = np.random.RandomState(4).normal(size=(4, 768)).astype(np.float32)
    result, raw, unit, tokens = metrics.mapper_evaluate(Model(), {"oracle": y, "mean_text": np.repeat(y.mean(0)[None], 4, 0)})
    self.assertEqual(result["mapper_seed"], 0)
    self.assertEqual(result["conditions"]["oracle"]["rvq"]["sequence_exact_first6"], 1)
    self.assertAlmostEqual(result["conditions"]["mean_text"]["embedding"]["predicted_variance"], 0)
    changed = tokens["oracle"].copy(); changed[:, 1] = 42
    r = metrics.token_metrics(changed, tokens["oracle"])
    self.assertAlmostEqual(r["position_match_first6"], 5 / 6)
    self.assertEqual(r["sequence_exact_first6"], 0)


class TrainingTest(Fixture):
  def test_artificial_training_evaluation_and_text_checkpoint(self):
    import torch
    from projection.direct_text_training import train_text, evaluate_text, load_text_checkpoint
    from projection.training import load_checkpoint as load_audio
    ds, _ = self.audited()
    caches = self.root / "caches"
    for name, dim in (("text", 768), ("clip", 512), ("imagebind", 1024)):
      synthetic_cache(caches, ds, name, dim)
    run = self.root / "run"; run.mkdir()
    for name in ("clip", "imagebind"):
      cfg = data.read(cli.ROOT / f"projection/configs/direct_text/museva_tags_{name}.json")
      cfg["wandb"]["enabled"] = False
      cfg["training"].update(epochs=2, batch_size=2, num_threads=1)
      cfg["projection"].update(hidden_dim=8, dropout=0.)
      file = self.root / f"{name}.json"; data.save(file, cfg)
      train_text(ds, caches, run / name, file, device="cpu")
      cp = load_text_checkpoint(run / name / "best.pt")
      self.assertEqual(cp["output_space"], data.SPACE)
      self.assertEqual(cp["model_config"]["input_dim"], 512 if name == "clip" else 1024)
      with self.assertRaises(ValueError):
        load_audio(run / name / "best.pt")
      first = torch.load(run / name / "checkpoints/epoch_0001.pt", weights_only=True)
      last = torch.load(run / name / "last.pt", weights_only=True)
      self.assertTrue(any(not torch.equal(first["state_dict"][k], last["state_dict"][k]) for k in first["state_dict"]))
    result = evaluate_text(ds, caches, run, run / "evaluation")
    self.assertEqual(set(result["splits"]), {"train", "val"})
    self.assertEqual(result["splits"]["val"]["oracle"]["embedding"]["mse"], 0)
    fake_audio = self.root / "audio.pt"; torch.save({"schema_version": 1, "output_space": "musiccoca_audio"}, fake_audio)
    with self.assertRaises(ValueError):
      load_text_checkpoint(fake_audio)

  def test_artificial_full_evaluation_and_report(self):
    from projection.direct_text_training import train_text, evaluate_text
    from projection.direct_text_runtime import mapped_evaluation
    from scripts.museva_direct_text_report import report, collect
    ds, audit = self.audited(); caches = self.root / "caches"
    for name, dim in (("text", 768), ("clip", 512), ("imagebind", 1024)):
      synthetic_cache(caches, ds, name, dim)
    run = self.root / "run"; run.mkdir(); (run / "dataset_audit").mkdir(); (run / "evaluation").mkdir()
    data.save(run / "dataset_audit/audit.json", audit)
    data.save(run / "run_config.json", cli.config(cli.DEFAULT))
    for name in ("clip", "imagebind"):
      cfg = data.read(cli.ROOT / f"projection/configs/direct_text/museva_tags_{name}.json")
      cfg["wandb"]["enabled"] = False; cfg["training"].update(epochs=1, batch_size=2, num_threads=1)
      cfg["projection"].update(hidden_dim=8, dropout=0.)
      file = self.root / f"{name}.json"; data.save(file, cfg); data.save(run / f"resolved_{name}.json", cfg)
      train_text(ds, caches, run / name, file, device="cpu")
    evaluate_text(ds, caches, run, run / "evaluation/text")
    class Model:
      def map_text_embeddings(self, x, **kwargs):
        return x * np.float32(2)
      def tokenize(self, x):
        return np.abs((x[:, :12] * 1000).astype(np.int32)) % 1024
    resources = self.root / "resources"; resources.mkdir()
    for name in ("mapper.tflite", "pretrained_vector_quantizer.tflite"):
      (resources / name).write_bytes(b"synthetic; never loaded")
    mapped_evaluation(ds, run / "evaluation/text", run / "evaluation/mapper", resources, 42, model=Model())
    latency = {"models": {name: {"warm": {"image_to_rvq": {"median_seconds": .01, "p95_seconds": .02}}}
                          for name in ("clip", "imagebind")}}
    data.save(run / "evaluation/latency.json", latency)
    # Only plotting is delegated; input artifacts are synthetic and temporary.
    import subprocess
    python = cli.executable('../.venv-diagnostics-plot/bin/python')
    subprocess.run([str(python), '-B', '-c',
       'import sys;sys.path.insert(0,sys.argv[1]);from scripts.museva_direct_text_report import plots;plots(sys.argv[2])',
       str(cli.ROOT), str(run)], check=True, capture_output=True, text=True)
    report(run, self.root / "report.md")
    self.assertIn("Q7", (self.root / "report.md").read_text())
    self.assertTrue((run / "comparison/text_comparison.csv").is_file())
    self.assertTrue((run / "comparison/rvq6.png").is_file())
    self.assertEqual(set(collect(run)[1]["conditions"]), {"oracle", "clip", "imagebind", "mean_text", "clip_prototype", "imagebind_prototype", "clip_shuffled", "imagebind_shuffled"})

  def test_loss_and_gradient_update_artificial(self):
    import torch
    from projection.model import ProjectionMLP, loss_terms
    model = ProjectionMLP(512, hidden_dim=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    before = [p.clone().detach() for p in model.parameters()]
    p = model(torch.ones(2, 512)); y = torch.ones(2, 768)
    total, mse, cosine, norm = loss_terms(p, y, {"mse_weight": 1., "cosine_weight": .1, "norm_weight": 0.})
    self.assertTrue(torch.allclose(total, mse + .1 * cosine))
    total.mean().backward(); optimizer.step()
    self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, model.parameters())))


class OrchestrationTest(Fixture):
  def test_dry_run_never_calls_workers_or_training(self):
    ds, analysis = self.audited()
    with patch.object(cli, "preflight", return_value=(ds, analysis, {"status": "passed"})), patch.object(cli, "run_all", side_effect=AssertionError), patch.object(cli, "worker", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(cli.main([]), 0)
      self.assertEqual(cli.main(["--dry-run"]), 0)
    for flags in (["--stage", "text_cache"], ["--mapper-server"]):
      with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
        cli.main(flags)

  def test_config_rejects_audio_and_wrong_teacher(self):
    c = data.read(cli.DEFAULT)
    file = self.root / "config.json"
    data.save(file, c)
    c["mapper_output"] = "raw"; file.write_text(json.dumps(c))
    with self.assertRaises(ValueError):
      cli.config(file)

  def test_fail_fast_and_collision(self):
    ds, analysis = self.audited()
    cfg = cli.config(cli.DEFAULT); cfg["output"] = str(self.root / "run"); cfg["report"] = str(self.root / "result.md")
    calls = []
    def runner(command, **kwargs):
      stage = command[-1]; calls.append(stage)
      return types.SimpleNamespace(returncode=2 if stage == "clip_cache" else 0)
    with patch.object(cli, "preflight", return_value=(ds, analysis, {"status": "passed"})), patch.object(cli, "stage_complete"), contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(cli.run_all(cfg, cli.DEFAULT, runner=runner), 1)
    self.assertEqual(calls, ["text_cache", "clip_cache"])
    summary = data.read(self.root / "run/pipeline_summary.json")
    self.assertEqual(summary["stages"]["train_clip"]["status"], "not_run")
    with self.assertRaises(FileExistsError):
      cli.run_all(cfg, cli.DEFAULT, runner=runner)

  def test_success_exit_without_artifacts_is_not_completed(self):
    cfg = cli.config(cli.DEFAULT); cfg["output"] = str(self.root / "absent")
    with self.assertRaises(FileNotFoundError):
      cli.stage_complete("train_clip", cfg)

  def test_python_venv_symlink_is_preserved(self):
    path = cli.executable('../.venv/bin/python')
    self.assertIn('.venv', str(path))
    self.assertEqual(path.name, 'python')


if __name__ == "__main__":
  unittest.main()
