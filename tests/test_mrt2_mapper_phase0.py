"""AGENTS16 contracts with synthetic arrays/interpreters only; no real inference."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import tempfile
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np

from magenta_rt import musiccoca
from scripts import mrt2_mapper_phase0 as phase


class FakeMapper:
  def __init__(self):
    self.inputs = {}
    self.noises = []
    self.result = None
    self.bad = None
    self.delay = False

  def get_input_details(self):
    return [{"index": i, "shape": np.array([1, 768]), "dtype": np.float32} for i in (0, 1)]

  def get_output_details(self):
    return [{"index": 2, "shape": np.array([1, 768]), "dtype": np.float32}]

  def set_tensor(self, i, value):
    self.inputs[i] = value.copy()
    if self.delay:
      time.sleep(.001)

  def invoke(self):
    self.noises.append(self.inputs[1].copy())
    self.result = self.inputs[0] * np.float32(.3) + self.inputs[1]
    if self.bad is not None:
      self.result[:] = self.bad

  def get_tensor(self, i):
    return self.result.copy()


class FakeText(FakeMapper):
  def get_input_details(self):
    return [{"index": 0, "shape": np.array([1, 128]), "dtype": np.int32},
            {"index": 1, "shape": np.array([1, 128]), "dtype": np.float32}]

  def invoke(self):
    seed = int(self.inputs[0].sum())
    self.result = np.random.RandomState(seed).normal(size=(1, 768)).astype(np.float32)


class FakeVocab:
  def EncodeAsIds(self, text):
    return [int(hashlib.sha256(text.encode()).hexdigest()[:6], 16) % 10000]


class FakeRVQ(FakeMapper):
  def get_input_details(self):
    return [{"index": 0, "shape": np.array([1, 768]), "dtype": np.float32}]

  def invoke(self):
    self.result = (np.abs(self.inputs[0][0, :12] * 99).astype(np.int32) % 1024).reshape(12, 1)


def make_model():
  model = musiccoca.MusicCoCa(resource_dir="/does-not-exist", lazy=True)
  model._mapper = FakeMapper()
  model._text_encoder = FakeText()
  model._vocab = FakeVocab()
  model._quantizer = FakeRVQ()
  return model


class GuardedTest(unittest.TestCase):
  def setUp(self):
    self.guard = patch.object(musiccoca, "_make_interpreter", side_effect=AssertionError("REAL MODEL FORBIDDEN"))
    self.guard.start()
    self.addCleanup(self.guard.stop)


class MapperApiTest(GuardedTest):
  def setUp(self):
    super().setUp()
    self.model = make_model()
    self.vector = np.linspace(-2, 2, 768, dtype=np.float32)

  def test_vector_and_batch_shape(self):
    for values in (self.vector, self.vector[None], np.stack([self.vector, self.vector * 2])):
      with self.subTest(shape=values.shape):
        result = self.model.map_text_embeddings(values)
        self.assertEqual(result.shape, values.shape)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(result, axis=-1), 1., atol=1e-6)

  def test_raw_unit_and_unchanged_input(self):
    before = self.vector.copy()
    raw = self.model.map_text_embeddings(self.vector, normalize=False)
    result = self.model.map_text_embeddings(self.vector)
    np.testing.assert_array_equal(result, raw / np.linalg.norm(raw))
    np.testing.assert_array_equal(self.vector, before)

  def test_exact_pre_refactor_algorithm(self):
    # Independent copy of the old RandomState/set/invoke/get/float32/L2 policy.
    for seed in (0, 1, 42, 2**32 - 1):
      interpreter = FakeMapper()
      noise = np.random.RandomState(seed).randn(*self.vector.shape).astype(np.float32)
      interpreter.set_tensor(0, self.vector.reshape(1, 768))
      interpreter.set_tensor(1, noise.reshape(1, 768))
      interpreter.invoke()
      raw = interpreter.get_tensor(2).flatten().astype(np.float32)
      old = raw / np.linalg.norm(raw)
      np.testing.assert_array_equal(old, self.model.map_text_embeddings(self.vector, seed=seed))

  def test_fixed_seed_batch_restarts_noise(self):
    result = self.model.map_text_embeddings(np.stack([self.vector] * 3), seed=np.int64(42))
    for row in result:
      np.testing.assert_array_equal(row, result[0])
    for noise in self.model._mapper.noises:
      np.testing.assert_array_equal(noise.ravel(), np.random.RandomState(42).randn(768).astype(np.float32))
    changed = self.model.map_text_embeddings(self.vector, seed=1)
    self.assertFalse(np.array_equal(changed, result[0]))

  def test_global_rng_unchanged(self):
    state = np.random.get_state()
    self.model.map_text_embeddings(self.vector)
    after = np.random.get_state()
    for a, b in zip(state, after):
      np.testing.assert_equal(a, b)

  def test_bad_shapes_rejected_before_interpreter(self):
    for shape in ((), (767,), (1, 769), (0, 768), (1, 1, 768)):
      with self.subTest(shape=shape), self.assertRaises(ValueError):
        self.model.map_text_embeddings(np.ones(shape, np.float32))
    self.assertEqual(self.model._mapper.noises, [])

  def test_no_implicit_dtype_conversion(self):
    for value in (self.vector.tolist(), self.vector.astype(np.float64), self.vector.astype(np.int32)):
      with self.assertRaises(TypeError):
        self.model.map_text_embeddings(value)

  def test_nonfinite_input(self):
    for invalid in (np.nan, np.inf, -np.inf):
      vector = self.vector.copy()
      vector[4] = invalid
      with self.assertRaises(ValueError):
        self.model.map_text_embeddings(vector)

  def test_zero_overflow_underflow_norm(self):
    for value in (0., 1e38, 1e-38):
      with self.subTest(value=value), self.assertRaises(ValueError):
        self.model.map_text_embeddings(np.full(768, value, np.float32))

  def test_invalid_output_norm_and_nonfinite_even_raw(self):
    for value in (0, np.nan, np.inf, 1e38):
      self.model._mapper.bad = value
      for normalize in (False, True):
        with self.subTest(value=value, normalize=normalize), self.assertRaises(ValueError):
          self.model.map_text_embeddings(self.vector, normalize=normalize)

  def test_seed_validation(self):
    for value in (True, np.bool_(False), 1., "0", None):
      with self.subTest(seed=value), self.assertRaises(TypeError):
        self.model.map_text_embeddings(self.vector, seed=value)
    for value in (-1, 2**32):
      with self.assertRaises(ValueError):
        self.model.map_text_embeddings(self.vector, seed=value)

  def test_space_and_normalization_validation(self):
    for space in ("musiccoca_audio", "musiccoca_audio_mapper_unit", "musiccoca_text_unit", None):
      with self.assertRaises(ValueError):
        self.model.map_text_embeddings(self.vector, input_space=space)
    with self.assertRaises(TypeError):
      self.model.map_text_embeddings(self.vector, normalize=1)

  def test_mapper_contract(self):
    with patch.object(self.model._mapper, "get_output_details", return_value=[
        {"index": 2, "shape": [1, 767], "dtype": np.float32}]):
      with self.assertRaises(ValueError):
        self.model.map_text_embeddings(self.vector)

  def test_string_uses_same_public_helper(self):
    with patch.object(self.model, "map_text_embeddings", wraps=self.model.map_text_embeddings) as wrapped:
      old = self.model.embed_batch_text(["soft jazz piano", "ambient electronic"], use_mapper=True, seed=42)
      self.assertEqual(wrapped.call_count, 2)
    text = self.model.embed_batch_text(["soft jazz piano", "ambient electronic"], use_mapper=False)
    np.testing.assert_array_equal(old, self.model.map_text_embeddings(text, seed=42))

  def test_mapper_calls_serialized(self):
    expected = [self.model.map_text_embeddings(self.vector * (i + 1), seed=i) for i in range(4)]
    self.model._mapper.delay = True
    with ThreadPoolExecutor(max_workers=4) as pool:
      futures = [pool.submit(self.model.map_text_embeddings, self.vector * (i + 1), seed=i) for i in range(4)]
      for result, reference in zip(futures, expected):
        np.testing.assert_array_equal(result.result(), reference)


class DiagnosticsTest(GuardedTest):
  def setUp(self):
    super().setUp()
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.root = Path(self.temp.name)
    self.cfg = phase.load_config(phase.DEFAULT_CONFIG)
    self.cfg["teacher_samples_per_split"] = 1
    self.cfg["latency_warm_repeats"] = 2
    self.teacher = self.root / "teacher.npy"
    np.save(self.teacher, np.linspace(1, 2, 768, dtype=np.float32))
    self.pf = {"resource_dir": "/fake", "assets": {}, "dependencies": {},
               "teachers": {"selection": [
                   {"split": split, "pair_id": f"pair:{split}", "path": str(self.teacher),
                    "sha256": phase.sha(self.teacher)} for split in ("train", "val")]}}

  def test_pipeline_all_six_tests_and_report(self):
    output, report = self.root / "out", self.root / "report.md"
    with patch.object(phase, "preflight", return_value=self.pf), contextlib_stdout():
      status = phase.execute(self.cfg, output, report, model_factory=make_model)
      self.assertEqual(status, 0, phase.read(output / "summary.json"))
    summary = phase.read(output / "summary.json")
    self.assertEqual(summary["tests"], dict.fromkeys("abcdef", "passed"))
    self.assertEqual(summary["status"], "passed")
    self.assertIn("Q8.", report.read_text())
    for space in phase.SPACES:
      self.assertTrue((output / f"{space}.npy").exists() or
                      (output / f"{space}_seed0.npy").exists())
    env = phase.read(output / "environment.json")
    self.assertFalse(env["training_started"])

  def test_a_mismatch_stops_b_through_f(self):
    model = make_model()
    original = model.embed_batch_text
    def altered(*args, **kwargs):
      result = original(*args, **kwargs)
      return result * np.float32(2) if kwargs.get("use_mapper") else result
    model.embed_batch_text = altered
    output, report = self.root / "failed", self.root / "failed.md"
    with patch.object(phase, "preflight", return_value=self.pf), contextlib_stdout():
      self.assertEqual(phase.execute(self.cfg, output, report, model_factory=lambda: model), 1)
    summary = phase.read(output / "summary.json")
    self.assertEqual(summary["failed_stage"], "a")
    self.assertTrue(all(summary["tests"][k] == "not_run" for k in "bcdef"))
    self.assertIn("開始を推奨しません", report.read_text())

  def test_exception_recorded_nonzero(self):
    output, report = self.root / "error", self.root / "error.md"
    with patch.object(phase, "preflight", return_value=self.pf), contextlib_stdout():
      def bad_factory():
        raise RuntimeError("synthetic construction failure")
      self.assertEqual(phase.execute(self.cfg, output, report, model_factory=bad_factory), 1)
    self.assertIn("synthetic construction failure", (output / "logs/failure.log").read_text())

  def test_dry_run_and_default_never_call_execute_or_import_models(self):
    for flags in ([], ["--dry-run"]):
      with patch.object(phase, "preflight", return_value=self.pf), patch.object(phase, "execute", side_effect=AssertionError), contextlib_stdout():
        self.assertEqual(phase.main(flags), 0)
    self.assertFalse((self.root / "out").exists())

  def test_run_flag_is_required_and_conflicting_flags_fail(self):
    with patch.object(phase, "execute", return_value=7) as execute:
      self.assertEqual(phase.main(["--run"]), 7)
      execute.assert_called_once()
    with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
      phase.main(["--run", "--dry-run"])

  def test_d_does_not_open_test_array(self):
    diagnostic = phase.Diagnostics(make_model(), self.cfg, self.root,
                                    {"preflight": self.pf}, make_model)
    self.pf["teachers"]["selection"][0]["split"] = "test"
    with patch.object(np, "load", side_effect=AssertionError("no test arrays")):
      with self.assertRaises(ValueError):
        diagnostic.test_d()

  def test_config_rejects_audio_space(self):
    self.cfg["input_space"] = "musiccoca_audio"
    path = self.root / "config.json"
    phase.save(path, self.cfg)
    with self.assertRaises(ValueError):
      phase.load_config(path)

  def test_saved_space_validation(self):
    diagnostic = phase.Diagnostics(make_model(), self.cfg, self.root, {}, make_model)
    with self.assertRaises(ValueError):
      diagnostic.array("bad", np.ones(768, np.float32), "ambiguous_768")

  def test_report_and_output_not_overwritten(self):
    report = self.root / "existing.md"
    report.write_text("existing")
    with self.assertRaises(FileExistsError):
      phase.preflight(self.cfg, self.root / "new", report)
    with self.assertRaises(FileExistsError):
      phase.execute(self.cfg, self.root, self.root / "new.md", model_factory=make_model)
    self.assertEqual(report.read_text(), "existing")

  def test_preflight_sha_missing_path_and_no_model_import(self):
    resource = self.root / "resources"
    resource.mkdir()
    self.cfg["resource_dir"] = str(resource)
    with self.assertRaises(FileNotFoundError):
      phase.preflight(self.cfg, self.root / "new", self.root / "new.md")
    for name in (*self.cfg["expected_sha256"], "spm.model"):
      (resource / name).write_bytes(b"synthetic-file")
    with self.assertRaisesRegex(ValueError, "Model SHA mismatch"):
      phase.preflight(self.cfg, self.root / "new", self.root / "new.md")
    self.cfg["expected_sha256"] = {name: phase.sha(resource / name) for name in self.cfg["expected_sha256"]}
    with patch.object(phase, "teacher_selection", return_value={}), contextlib_stdout():
      result = phase.preflight(self.cfg, self.root / "new", self.root / "new.md")
    self.assertFalse(result["models_loaded"])

  def test_fixed_teacher_selection_excludes_test_files(self):
    cache = self.root / "cache"
    cache.mkdir()
    teacher = cache / "mean.npy"
    np.save(teacher, np.ones(768, np.float32))
    contract = {"normalization": "raw", "assets": [
        {"name": "pretrained_vector_quantizer.tflite", "sha256": "fake-rvq"}]}
    manifest = {"schema_version": 1, "kind": "audio", "status": "complete", "synthetic": False,
                "contract": contract, "contract_fingerprint": phase.fingerprint(contract),
                "pairs": [{"pair_id": split, "split": split} for split in ("test", "val", "train")],
                "refs": {split: {"pooling": "mean", "key": split} for split in ("test", "val", "train")},
                "entries": {split: {"mean": "FORBIDDEN-MISSING.npy" if split == "test" else "mean.npy",
                            "sha256": {"mean": phase.sha(teacher)}} for split in ("test", "val", "train")}}
    manifest["fingerprint"] = phase.fingerprint(manifest)
    phase.save(cache / "manifest.json", manifest)
    selection = phase.teacher_selection(cache, 1, "fake-rvq")
    self.assertEqual([r["split"] for r in selection["selection"]], ["train", "val"])
    self.assertEqual(selection["test_arrays_read"], 0)
    teacher.write_bytes(b"changed")
    with self.assertRaisesRegex(ValueError, "SHA mismatch"):
      phase.teacher_selection(cache, 1, "fake-rvq")

  def test_token_change_positions(self):
    a = np.arange(12)
    b = a.copy()
    b[[2, 8]] = 100
    result = phase.token_difference(a, b)
    self.assertEqual(result["changed_first6"], 1)
    self.assertEqual(result["changed_all12"], 2)
    self.assertEqual(result["first_changed_level_1based"], 3)

  def test_native_and_python_stage_logs(self):
    log = self.root / "stage.log"
    stderr = sys.stderr
    with phase.stage_log(log):
      print("python output")
      os.write(2, b"native stderr\n")
    self.assertIs(sys.stderr, stderr)
    self.assertIn("python output", log.read_text())
    self.assertIn("native stderr", log.read_text())


def contextlib_stdout():
  import contextlib
  return contextlib.redirect_stdout(io.StringIO())


if __name__ == "__main__":
  unittest.main()
