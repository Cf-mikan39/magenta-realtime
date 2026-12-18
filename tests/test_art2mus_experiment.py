"""Runner completion markers must never conceal a failed/different command."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from scripts.art2mus_projection_experiment import step


class RunnerTest(unittest.TestCase):
  def test_completed_stage_is_reused_only_for_identical_command(self):
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      args = ["-c", "from pathlib import Path; Path('" + str(root / "once") + "').open('x').close()"]
      step(root, "once", sys.executable, args)
      step(root, "once", sys.executable, args)
      state = json.loads((root / "stages/once.json").read_text())
      self.assertEqual(state["status"], "complete")
      with self.assertRaises(ValueError):
        step(root, "once", sys.executable, ["-c", "raise SystemExit(0)"])

  def test_failure_is_explicit_and_cannot_be_silently_skipped_on_resume(self):
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      args = ["-c", "raise SystemExit(3)"]
      with self.assertRaises(RuntimeError):
        step(root, "failed", sys.executable, args)
      state = json.loads((root / "stages/failed.json").read_text())
      self.assertEqual(state["status"], "failed")
      self.assertEqual(state["returncode"], 3)
      with self.assertRaises(ValueError):
        step(root, "failed", sys.executable, args)

  def test_explicit_retry_preserves_failed_attempt_and_records_new_result(self):
    from scripts import art2mus_projection_experiment as runner
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      flag = root / "ready"
      args = ["-c", "from pathlib import Path; raise SystemExit(0 if Path('" + str(flag) + "').exists() else 3)"]
      with self.assertRaises(RuntimeError):
        step(root, "retry", sys.executable, args)
      flag.touch()
      with mock.patch.object(runner, "RETRY_FAILED", True):
        step(root, "retry", sys.executable, args)
      self.assertEqual(json.loads((root / "stages/retry.json").read_text())["status"], "failed")
      self.assertEqual(json.loads((root / "stages/retry_retry001.json").read_text())["status"], "complete")


class CachePartitionTest(unittest.TestCase):
  def test_same_audio_bytes_and_interval_never_run_in_different_shards(self):
    from scripts.cache_art2mus_audio_parallel import partition
    from projection.dataset import Pair
    pairs = [Pair("p1", "i1", "i1", "a1", "a1", split="train", duration_seconds=30),
             Pair("p2", "i2", "i2", "a2", "a2", split="train", duration_seconds=30),
             Pair("p3", "i3", "i3", "a3", "a3", split="val", duration_seconds=10)]
    shards = partition(pairs, {"a1": "same", "a2": "same", "a3": "different"}, 2)
    self.assertTrue(any({"p1", "p2"} <= {p.pair_id for p in s} for s in shards))
    self.assertEqual({p.pair_id for s in shards for p in s}, {"p1", "p2", "p3"})

  def test_merge_preserves_full_fixed_pairs_contract_arrays_and_checksums(self):
    import numpy as np
    from scripts.cache_art2mus_audio_parallel import merge
    from projection.cache import finish_cache, Cache, prepare_pairs
    from projection.common import save_array, sha256, fingerprint
    from projection.dataset import Pair, write_pairs
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      pairs = []
      for i, split in enumerate(("train", "val")):
        image, audio = root / f"i{i}", root / f"a{i}"
        image.write_bytes(f"image{i}".encode()); audio.write_bytes(f"audio{i}".encode())
        pairs.append(Pair(str(i), str(i), str(image), str(i), str(audio), split=split))
      source = root / "pairs.csv"; write_pairs(source, pairs)
      _, hashes = prepare_pairs(source)
      directories = []
      for i, pair in enumerate(pairs):
        directory = root / f"shard{i}"
        (directory / "features").mkdir(parents=True)
        key = fingerprint([hashes[pair.audio_path], 0., None])
        files = {"mean": f"features/{key}.mean.npy", "windows": f"features/{key}.windows.npy"}
        save_array(directory / files["mean"], np.full(768, i + 1, dtype=np.float32))
        save_array(directory / files["windows"], np.full((2, 768), i + 1, dtype=np.float32))
        entry = {**files, "windows_shape": [2, 768], "sha256": {k: sha256(directory / v) for k, v in files.items()},
                 "source_sha256": hashes[pair.audio_path]}
        finish_cache(directory, "audio", [pair], {"model": "test", "normalization": "raw"},
                     {key: entry}, {pair.pair_id: {"key": key, "pooling": "mean", "window_index": None}})
        directories.append(directory)
      merge(source, directories, root / "merged")
      cache = Cache(root / "merged", "audio")
      self.assertEqual(cache.pairs, pairs)
      for i, pair in enumerate(pairs):
        np.testing.assert_array_equal(cache.audio(pair.pair_id), np.full(768, i + 1, dtype=np.float32))


class TrainingLauncherTest(unittest.TestCase):
  def test_user_entity_mode_learning_rate_and_names_reach_effective_config_without_network(self):
    from types import SimpleNamespace
    from scripts import art2mus_projection_train as launcher
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp); config = root / "custom.json"
      config.write_text(json.dumps({"training": {"learning_rate": .0002},
          "wandb": {"entity": "example-team", "mode": "online", "name": "myrun"}}))
      args = SimpleNamespace(config=config, run_dir=root / "run", cache_root=root / "cache",
          model="clip", resume=None, device="cpu", dry_run=False, stage="train", split="val")
      with mock.patch.object(launcher, "cache_ids", return_value={"clip": {"image": "i", "audio": "a"}}), \
           mock.patch.object(launcher.runner, "step") as execute:
        launcher.run(args)
      saved = json.loads((root / "run/config.json").read_text())
      self.assertEqual(saved["wandb"]["entity"], "example-team")
      self.assertEqual(saved["wandb"]["mode"], "online")
      self.assertEqual(saved["training"]["learning_rate"], .0002)
      self.assertIn("myrun_P-A1", execute.call_args.args[3])
      self.assertEqual(execute.call_args.args[2], sys.executable)

  def test_dry_run_does_not_create_run_directory_or_execute_training(self):
    from types import SimpleNamespace
    from scripts import art2mus_projection_train as launcher
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp); config = root / "config.json"
      config.write_text("{}")
      args = SimpleNamespace(config=config, run_dir=root / "run", cache_root=root / "cache",
          model="both", resume=None, device="cpu", dry_run=True, stage="all", split="test")
      with mock.patch.object(launcher, "cache_ids", return_value={}), \
           mock.patch.object(launcher.runner, "step") as execute, mock.patch("builtins.print") as output:
        launcher.run(args)
      execute.assert_not_called()
      self.assertFalse(args.run_dir.exists())
      self.assertEqual(output.call_count, 10)

  def test_test_evaluation_rejects_changed_validation_checkpoint_before_execution(self):
    from types import SimpleNamespace
    from scripts import art2mus_projection_train as launcher
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp); config = root / "config.json"
      config.write_text("{}")
      model = root / "run/P-A1"; model.mkdir(parents=True)
      (model / "best.pt").write_bytes(b"changed checkpoint")
      validation = root / "run/P-A1_val"; validation.mkdir()
      (validation / "evaluation.json").write_text(json.dumps({"checkpoint_sha256": "old checkpoint"}))
      args = SimpleNamespace(config=config, run_dir=root / "run", cache_root=root / "cache",
          model="clip", resume=None, device="cpu", dry_run=False, stage="evaluate", split="test")
      with mock.patch.object(launcher, "cache_ids", return_value={"clip": {}}), \
           mock.patch.object(launcher.runner, "step") as execute:
        with self.assertRaisesRegex(ValueError, "same selected best checkpoint"):
          launcher.run(args)
      execute.assert_not_called()
      self.assertFalse((root / "run/P-A1_selection_lock.json").exists())


if __name__ == "__main__":
  unittest.main()
