"""Synthetic/Mock-only pilot checks. No real model imports/inference/GPU use."""
import ast
import contextlib
import io
import json
import logging
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from projection.direct_text_data import read, save, digest, table
from projection.pilot_inputs import ROOT, METHODS, GENERATION, select_images, preflight
from projection.pilot_runtime import (generate_independent, audio_diagnostics, map_condition,
    generate_clips, prepare_run, verify_manifest)
from projection.pilot_listening import package
from projection.pilot_scores import load_scores, summarize, report, export_analysis
from scripts import museva_direct_text_phase2_pilot as cli


class Sequence:
    def __init__(self, values):
        self.values = values

    @classmethod
    def from_values(cls, values):
        return cls(values)

    @classmethod
    def concatenate_sequences(cls, values):
        return cls(np.concatenate([v.values for v in values], axis=1))


def original_api_mock():
    """Execute the *actual* generate/build source with array/sampler stubs.

    This exercises production mask timing, CFG tokens and state=None handling
    without importing JAX or constructing any pretrained model.
    """
    from magenta_rt.live_compat import mask_musiccoca_tail
    tree = ast.parse((ROOT / "magenta_rt/jax/system.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MagentaRT2System")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("generate", "_build_conditioning")]
    cfg = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "discretize_cfg")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, cfg, ast.ClassDef(
        name="Original", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    ns = dict(np=np, jnp=np, sl=SimpleNamespace(Sequence=Sequence),
              jax=SimpleNamespace(device_get=lambda a: a),
              audio=SimpleNamespace(Waveform=lambda samples, sample_rate: SimpleNamespace(samples=samples, sample_rate=sample_rate)),
              time=time, logger=logging.getLogger(__name__), NUM_RESERVED_TOKENS=6,
              mask_musiccoca_tail=mask_musiccoca_tail)
    exec(compile(module, "<original generate/build with mock sampler>", "exec"), ns)
    mrt = ns["Original"]()
    for k, v in GENERATION.items():
        setattr(mrt, k, v)
    mrt._num_musiccoca_tokens, mrt._num_notes, mrt._drum_tokens, mrt._cfg_tokens = 12, 128, 1, 3
    mrt._params, mrt._sample_rate, mrt.total_inits, mrt.states = None, 48000, 0, []
    mrt._style_model = SimpleNamespace(tokenize=lambda _: np.arange(12, dtype=np.int32))
    mrt.tokenize_style = mrt._style_model.tokenize
    def init(params, constants):
        mrt.total_inits += 1
        state = {"steps": 0, "donated": False}
        mrt.states.append(state)
        return state
    def step(params, block, constants, state):
        if state["donated"]:
            raise AssertionError("Reused donated state")
        state["donated"] = True
        new = {"steps": state["steps"] + 1, "donated": False}
        samples = np.full((1, 1920, 2), .01 * new["steps"], dtype=np.float32)
        return Sequence(samples), new, None
    mrt._jit_init_state, mrt._jit_streaming_step = init, step
    return mrt


class FakeMusic:
    def map_text_embeddings(self, raw, seed, normalize):
        assert seed == 0
        a = np.asarray(raw, np.float32).copy()
        return a / np.linalg.norm(a) if normalize else a

    def tokenize(self, _):
        return np.arange(12, dtype=np.int32)


def fixture(root, methods=METHODS):
    images = []
    for i in range(3):
        file = root / f"image_{i}.png"
        Image.new("RGB", (20, 12), (i * 60, 50, 200)).save(file)
        images.append(dict(id=f"sample{i}", group_id=f"group{i}", split="val", image_path=str(file), image_sha256=digest(file),
                           genre=f"genre{i}", emotion=f"emotion{i}", arousal=i * 4, encoder_text=f"secret full tags {i}",
                           music_tags=f"secret full tags {i}", music_caption="secret caption", selection_reason="metadata-only"))
    config = read(ROOT / "projection/configs/direct_text/museva_phase2_pilot.json")
    plan = dict(signature="synthetic-signature", selected=images, methods=list(methods), frames=2,
                clip_count=len(images) * len(methods), checkpoints={}, text_contract={}, mapper_models={},
                sources={str(Path(config["mrt2_checkpoint"])): "mock-weight-sha"}, environment={"mock": True, "gpu": "mock"},
                mode="main", seconds=.08, config=config)
    r = np.ones((3, 768), np.float32)
    raw = {m: r.copy() for m in methods}
    ref = {m: dict(mapper_unit=np.stack([x / np.linalg.norm(x) for x in r]),
                   rvq12=np.tile(np.arange(12, dtype=np.int32), (3, 1))) for m in methods}
    return plan, raw, ref


class PilotTests(unittest.TestCase):
    def test_actual_generation_path_fresh_state_masks_and_offset(self):
        mrt = original_api_mock()
        original = mrt._jit_init_state
        a, ca = generate_independent(mrt, np.ones(768, np.float32), np.arange(12), 3, 6)
        b, cb = generate_independent(mrt, np.ones(768, np.float32), np.arange(12), 3, 6)
        np.testing.assert_array_equal(a.samples, b.samples)
        self.assertEqual(mrt.total_inits, 2)
        self.assertIsNot(mrt.states[0], mrt.states[1])
        self.assertIs(mrt._jit_init_state, original)
        self.assertEqual(ca["positive"][:12], [7, 8, 9, 10, 11, 12, 6, 6, 6, 6, 6, 6])
        self.assertEqual(ca["cfg_tokens"], [20, 24, 12])
        self.assertEqual(ca["negative"]["musiccoca"][:12], [6] * 12)
        self.assertEqual(ca["streaming_steps"], 3)
        self.assertNotIn("_build_conditioning", mrt.__dict__)

    def test_invalid_actual_condition_fails_and_restores(self):
        mrt = original_api_mock()
        mrt.musiccoca_masked_tail_levels = 0
        original = mrt._jit_streaming_step
        with self.assertRaisesRegex(ValueError, "mask"):
            generate_independent(mrt, np.ones(768, np.float32), np.arange(12), 2, 6)
        self.assertIs(mrt._jit_streaming_step, original)
        self.assertEqual(mrt.total_inits, 0)

    def test_mapper_contract_and_phase1_mismatch(self):
        raw = np.ones(768, np.float32)
        ref = dict(mapper_unit=raw / np.linalg.norm(raw), rvq12=np.arange(12, dtype=np.int32))
        m, unit, tokens, _ = map_condition(FakeMusic(), raw, ref)
        np.testing.assert_array_equal(unit, m / np.linalg.norm(m))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            map_condition(FakeMusic(), raw, {**ref, "rvq12": np.zeros(12, np.int32)})
        for invalid in (np.zeros(768, np.float32), np.full(768, np.nan, np.float32), raw.astype(np.float64)):
            with self.assertRaises(ValueError):
                map_condition(FakeMusic(), invalid, ref)

    def test_audio_anomalies_not_quality_labels(self):
        a = np.zeros((1920, 2), np.float32)
        self.assertTrue(audio_diagnostics(a, 48000, 1)["silent"])
        a[0, 0] = 2
        self.assertTrue(audio_diagnostics(a, 48000, 1)["clipping_or_overrange"])
        a[0, 1] = np.nan
        self.assertEqual(audio_diagnostics(a, 48000, 1)["nonfinite_samples"], 1)
        with self.assertRaises(ValueError):
            audio_diagnostics(a, 44100, 1)

    def test_selection_reproducible_diverse_group_disjoint(self):
        rows, metadata = [], []
        for i in range(20):
            rows.append(dict(id=f"id{i}", group_id=f"g{i//2}", split="val", encoder_text="tags"))
            metadata.append(dict(id=f"id{i}", genre=f"genre{i%5}", emotion=f"emotion{i%6}",
                arousal=(1, 5, 9)[i%3], lead_instruments="['Piano']", tempo=80, music_tags="tags",
                music_caption="caption", visual_caption="image", visual_tags=f"visual{i%4}"))
        a = select_images(metadata, rows, 6, 42)
        self.assertEqual(a, select_images(list(reversed(metadata)), list(reversed(rows)), 6, 42))
        self.assertEqual(len({r["group_id"] for r in a}), 6)
        self.assertEqual([r["arousal_bin"] for r in a[:3]], ["low", "high", "mid"])
        with self.assertRaises(ValueError):
            select_images(metadata, rows[:-1], 6, 42)

    def test_generation_resume_blind_exports_and_aggregation(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            plan, raw, refs = fixture(base)
            root = base / "run"
            prepare_run(root, plan)
            mrt = original_api_mock()
            with contextlib.redirect_stdout(io.StringIO()):
                manifests = generate_clips(root, plan, raw, refs, {}, FakeMusic(), mrt, 6)
                again = generate_clips(root, plan, raw, refs, {}, FakeMusic(), mrt, 6)
            self.assertEqual(len(manifests), 18)
            self.assertEqual(mrt.total_inits, 18)
            self.assertEqual(manifests, again)
            with self.assertRaises(ValueError):
                verify_manifest(root, manifests[0], "wrong-config")
            key = package(root, plan, manifests)
            self.assertEqual(key, package(root, plan, manifests))
            public = root / "listening"
            self.assertFalse((public / "blind_key.json").exists())
            html = (public / "index.html").read_text()
            for forbidden in [*[json.dumps(m) for m in METHODS], "secret full tags", "secret caption", *[r["id"] for r in plan["selected"]]]:
                self.assertNotIn(forbidden, html)
            self.assertNotIn("fetch(", (public / "app.js").read_text())
            self.assertEqual(len(list((public / "assets").glob("*.wav"))), 18)
            empty = summarize([], {}, key, manifests, METHODS)
            self.assertEqual(empty["listening_status"], "未実施")
            self.assertEqual(empty["evaluator_count"], 0)
            scores_path = base / "scores.json"
            rows = []
            for clip, c in key["clips"].items():
                rows.append(dict(evaluator_id="rater1", image_id=c["image_id"], blind_clip_id=clip,
                    image_music_fit=5 if c["method"] == "clip" else 2, musical_naturalness=3, style_clarity=4,
                    overall=None, preferred="tie", comment='line1, quote"\nline2'))
            save(scores_path, dict(schema="music_pilot_scores_v1", package_id=key["package_id"], evaluator_id="rater1", rows=rows))
            parsed, prefs = load_scores([scores_path], key)
            stats = summarize(parsed, prefs, key, manifests, METHODS)
            self.assertEqual(stats["evaluator_count"], 1)
            self.assertEqual(stats["missing_rating_cells"], 18)
            self.assertEqual(stats["preferred_counts"]["tie"], 3)
            comparison = next(r for r in stats["paired_summary"] if r["method_a"] == "oracle" and r["method_b"] == "clip" and r["metric"] == "image_music_fit")
            self.assertEqual(comparison["image_mean_differences"]["mean"], -3)
            self.assertEqual(comparison["rating_pairs"], 3)
            self.assertIsNone(stats["method_scores"][0]["overall"]["mean"])
            export_analysis(base / "analysis", stats, [scores_path], key)
            report(base / "report.md", root, plan, manifests, stats)
            self.assertIn("評価者 **1人**", (base / "report.md").read_text())
            with self.assertRaises(FileExistsError):
                report(base / "report.md", root, plan, manifests)
            # Existing completed artifacts must fail checksum verification after corruption.
            wav = root / manifests[0]["wav"]
            with wav.open("ab") as f:
                f.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_manifest(root, manifests[0], plan["signature"])

    def test_nonfinite_generation_never_success_or_auto_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            plan, raw, refs = fixture(base, ("oracle",))
            root = base / "run"; prepare_run(root, plan)
            mrt = original_api_mock()
            step = mrt._jit_streaming_step
            def bad(*a):
                result, state, extra = step(*a)
                result.values[0, 0, 0] = np.nan
                return result, state, extra
            mrt._jit_streaming_step = bad
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                generate_clips(root, plan, raw, refs, {}, FakeMusic(), mrt, 6)
            self.assertEqual(mrt.total_inits, 1)
            self.assertFalse(list((root / "audio").rglob("*.wav")))
            self.assertEqual(len(list((root / "logs").rglob("failed.json"))), 1)

    def test_score_validation_csv_and_partial_pairing(self):
        key = dict(package_id="p", images={"I1": "source1"}, clips={
            "I1-C1": dict(image_id="I1", source_image_id="source1", method="oracle"),
            "I1-C2": dict(image_id="I1", source_image_id="source1", method="clip")})
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            row = dict(package_id="p", evaluator_id="x", image_id="I1", blind_clip_id="I1-C1",
                       image_music_fit=4, musical_naturalness="", style_clarity="", overall="", preferred="none", comment="")
            table(base / "a.csv", [row])
            rows, prefs = load_scores([base / "a.csv"], key)
            self.assertIsNone(rows[0]["overall"])
            self.assertEqual(prefs, {("x", "I1"): "none"})
            manifests = [dict(image_id="source1", method=m, text_cosine=.5, mapper_cosine=.5, rvq6_match=0, rvq12_match=0) for m in ("oracle", "clip")]
            stats = summarize(rows, prefs, key, manifests, ("oracle", "clip"))
            self.assertTrue(all(r["rating_pairs"] == 0 for r in stats["paired_summary"]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_scores([base / "a.csv", base / "a.csv"], key)
            for i, change in enumerate([dict(image_music_fit=6), dict(image_music_fit="nan"), dict(blind_clip_id="other"), dict(preferred="I2-C1"), dict(package_id="wrong")]):
                file = base / f"invalid{i}.csv"; table(file, [{**row, **change}])
                with self.assertRaises(ValueError):
                    load_scores([file], key)

    def test_run_collision(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); plan, _, _ = fixture(base)
            root = base / "run"; prepare_run(root, plan); prepare_run(root, plan)
            with self.assertRaisesRegex(ValueError, "collision"):
                prepare_run(root, {**plan, "signature": "different"})

    def test_default_cli_does_not_infer(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); plan, raw, refs = fixture(base)
            with patch.object(cli, "preflight", return_value=(plan, raw, refs, {})) as check, patch.object(cli, "execute") as run:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(["--output", str(base / "unused")]), 0)
                run.assert_not_called(); check.assert_called_once()
                self.assertFalse((base / "unused").exists())
            with self.assertRaises(ValueError):
                preflight({**plan["config"], "generation_seed": 42})
            with self.assertRaises(ValueError):
                preflight({**plan["config"], "mapper_seed": 1})

    def test_cli_end_to_end_mock_resume_and_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); plan, raw, refs = fixture(base)
            plan["sources"] = {}  # Synthetic test has no pretrained model files.
            # Traceability uses a dummy checksum, without reading this path.
            checkpoint = Path(plan["config"]["mrt2_checkpoint"])
            plan["sources"][str(checkpoint)] = "not-a-model"
            root, result = base / "run", base / "results.md"
            models = (FakeMusic(), original_api_mock(), 6, {"mock": True})
            with patch.object(cli, "real_models", return_value=models) as factory, patch.object(cli, "verify_sources"), contextlib.redirect_stdout(io.StringIO()):
                cli.execute(root, result, plan, raw, refs, {})
                factory.assert_called_once()
                self.assertEqual(read(root / "summary.json")["clip_count"], 18)
                cli.execute(root, result, plan, raw, refs, {})
                factory.assert_called_once()  # Completed exact-resume never loads models.
            self.assertIn("未実施", result.read_text())
            key = read(root / "evaluation/blind_key.json")
            scores_file = base / "scores.json"
            c, m = next(iter(key["clips"].items()))
            save(scores_file, {"schema": "music_pilot_scores_v1", "package_id": key["package_id"], "evaluator_id": "x",
                 "rows": [dict(evaluator_id="x", image_id=m["image_id"], blind_clip_id=c,
                               image_music_fit=3, musical_naturalness=None, style_clarity=None, overall=2, preferred="", comment="")]})
            original = digest(root / "summary.json")
            with patch.object(cli, "preflight", side_effect=AssertionError("No model/source preflight during scoring")), patch.object(cli, "real_models", side_effect=AssertionError("No inference")), contextlib.redirect_stdout(io.StringIO()):
                cli.main(["--aggregate", "--output", str(root), "--scores", str(scores_file)])
            self.assertEqual(digest(root / "summary.json"), original)
            self.assertEqual(len(list((root / "evaluation").glob("scores_*/report.md"))), 1)

    def test_paired_comparison_never_pairs_different_evaluators(self):
        key = dict(images={"I1": "s"}, clips={"a": {"method": "oracle"}, "b": {"method": "clip"}})
        rows = [dict(evaluator_id="x", image_id="I1", method="oracle", image_music_fit=5,
                     musical_naturalness=None, style_clarity=None, overall=None),
                dict(evaluator_id="y", image_id="I1", method="clip", image_music_fit=1,
                     musical_naturalness=None, style_clarity=None, overall=None)]
        manifests = [dict(image_id="s", method=m, text_cosine=1, mapper_cosine=1, rvq6_match=1, rvq12_match=1) for m in ("oracle", "clip")]
        stats = summarize(rows, {}, key, manifests, ("oracle", "clip"))
        self.assertEqual(stats["evaluator_count"], 2)
        self.assertTrue(all(r["rating_pairs"] == 0 for r in stats["paired_summary"]))


if __name__ == "__main__":
    unittest.main()
