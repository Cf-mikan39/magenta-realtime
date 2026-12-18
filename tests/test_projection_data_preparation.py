"""Dataset conversion and strict source/image split tests; no model or network."""

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import wave

from projection.common import write_csv, write_json
from projection.data_preparation import (as_pair, components, load_art2mus,
    load_emid, media_audit, ownership_candidate, publish, source_info,
    weighted_group_split, inventory, pilot)
from projection.dataset import Pair, assign_splits, read_pairs


class PreparationTest(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.root = Path(self.temp.name)

  def test_art2mus_official_column_json_maps_mp3_suffix_and_namespaces_ids(self):
    (self.root / "extra").mkdir()
    write_json(self.root / "extra/image_audio_subset_df.json", {
        "Image": {"0": "artist_work.jpg"}, "Audio": {"0": "old/fma_large/012/012345.mp3"}})
    row = load_art2mus(self.root)[0]
    self.assertEqual(row["audio_path"], str(self.root / "audio/fma_large/012/012345.mp3"))
    self.assertTrue(row["image_id"].startswith("art2mus:"))
    self.assertEqual(row["pooling"], "mean")
    self.assertEqual(row["source_row"], "0")
    self.assertEqual(row["duration_seconds"], 30.)

  def test_source_inference_preserves_offsets_and_only_removes_expansion_suffix(self):
    self.assertEqual(source_info("04F4xlWSFh0_75___150.mp3"),
                     ("04F4xlWSFh0_75.mp3", "04F4xlWSFh0_75", "04F4xlWSFh0"))
    self.assertEqual(source_info("106.m4a___172.mp3"), ("106.m4a.mp3", "106.m4a", ""))
    self.assertNotEqual(source_info("04F4xlWSFh0_75.mp3")[1], source_info("04F4xlWSFh0_80.mp3")[1])

  def test_emid_rejects_incorrect_inferred_metadata_or_pair_annotations(self):
    sample = {"Audio_Filename": "04F4xlWSFh0_75.mp3", "is_original_clip": "True",
        "sample_id": "04F4xlWSFh0_75", "source_clip_id": "wrong", "genre": "G",
        "youtube_id_inferred": "04F4xlWSFh0", "source_original_filename": "04F4xlWSFh0_75.mp3",
        "source_original_present": "True", "audio_path": "audio/test.mp3"}
    write_csv(self.root / "EMID_data.csv", [{k: sample[k] for k in ("Audio_Filename", "is_original_clip", "genre")}])
    write_csv(self.root / "samples.csv", [sample])
    with self.assertRaisesRegex(ValueError, "inference"):
      load_emid(self.root)

  def test_components_match_projection_split_equivalence_and_transitive_links(self):
    pairs = [Pair("p1", "i1", "a.jpg", "a1", "a.wav", group_id="clip1"),
             Pair("p2", "i2", "b.jpg", "a2", "b.wav", group_id="clip1", audio_source_id="yt1"),
             Pair("p3", "i3", "c.jpg", "a3", "c.wav", audio_source_id="yt1"),
             Pair("p4", "i4", "d.jpg", "a4", "d.wav")]
    hashes = {p: p for row in pairs for p in (row.image_path, row.audio_path)}
    self.assertEqual(sorted(map(len, components(pairs, hashes))), [1, 3])
    assigned = assign_splits(pairs, content_keys=hashes)
    self.assertEqual(len({p.split for p in assigned[:3]}), 1)
    weighted = weighted_group_split(pairs, [.8, .1, .1], 42, hashes)
    self.assertEqual(len({p.split for p in weighted[:3]}), 1)

  def candidate_fixture(self):
    rows, audit = [], {}
    for i in range(120):
      # Reuse images across otherwise independent sources to create bridges.
      image = self.root / f"image{i % 20}.jpg"
      audio = self.root / f"audio{i}.wav"
      image.touch(exist_ok=True); audio.touch()
      pair = Pair(f"emid:p{i}", f"emid:i{i % 20}", str(image), f"emid:a{i}", str(audio),
                  group_id=f"clip{i // 2}", image_source_id=f"pixel:{i % 20}", audio_source_id=f"video{i // 4}")
      rows.append({**asdict(pair), "genre": "A", "image_tag": "joy"})
      audit[str(image)] = {"sha256": f"i{i % 20}", "pixel_sha256": str(i % 20), "status": "ok"}
      audit[str(audio)] = {"sha256": f"a{i}", "status": "ok"}
    return rows, audit

  def test_candidates_preserve_source_disjointness_pixels_and_reproducibility(self):
    rows, audit = self.candidate_fixture()
    for policy in ("majority", "balanced_independent", "exclusive_only"):
      kept, dropped = ownership_candidate(rows, audit, 42, policy)
      self.assertEqual((kept, dropped), ownership_candidate(rows, audit, 42, policy))
      self.assertEqual(len(kept) + len(dropped), len(rows))
      for key in ("image_id", "group_id", "audio_source_id"):
        by_key = {}
        for row in kept:
          self.assertEqual(by_key.setdefault(row[key], row["split"]), row["split"])
      if kept:
        result = publish(self.root, policy, kept, dropped, audit, "candidate_not_selected", 42)
        self.assertFalse(any(result["leakage"].values()))
        self.assertEqual(result["status"], "candidate_not_selected")
        self.assertEqual(len(read_pairs(self.root / policy / "pairs.csv")), len(kept))

  def test_media_audit_loads_images_and_full_audio_and_marks_corruption(self):
    from PIL import Image
    image = self.root / "x.png"
    Image.new("RGB", (3, 2), color="red").save(image)
    result = media_audit((str(image), "image"))
    self.assertEqual(result["status"], "ok")
    self.assertEqual(result["width"], 3)
    audio = self.root / "x.wav"
    with wave.open(str(audio), "wb") as file:
      file.setnchannels(1); file.setsampwidth(2); file.setframerate(16000)
      file.writeframes(b"\x00\x00" * 3200)
    result = media_audit((str(audio), "audio"))
    self.assertEqual(result["status"], "ok")
    self.assertTrue(result["full_decode_verified"])
    self.assertAlmostEqual(result["duration_seconds"], .2, places=3)
    audio.write_bytes(b"broken")
    self.assertEqual(media_audit((str(audio), "audio"))["status"], "error")

  def test_journal_resume_rechecks_changed_files_and_reuses_unchanged_records(self):
    image, audio = self.root / "i.jpg", self.root / "a.wav"
    image.write_bytes(b"image"); audio.write_bytes(b"audio")
    records = [{"path": str(p), "kind": k, "bytes": p.stat().st_size,
        "mtime_ns": p.stat().st_mtime_ns, "sha256": "old", "status": "ok"}
        for p, k in ((image, "image"), (audio, "audio"))]
    journal = self.root / "journal.jsonl"
    journal.write_text("\n".join(json.dumps(r) for r in records) + '\n{"incomplete":')
    audio.write_bytes(b"changed audio")
    row = asdict(Pair("p", "i", str(image), "a", str(audio)))
    def audit(item):
      self.assertEqual(item, (str(audio), "audio"))
      return {**records[1], "bytes": audio.stat().st_size, "sha256": "new"}
    with mock.patch("projection.data_preparation.load_art2mus", return_value=[row]), \
         mock.patch("projection.data_preparation.load_emid", return_value=[]), \
         mock.patch("projection.data_preparation.media_audit", side_effect=audit) as worker:
      inventory(self.root, self.root, self.root / "resumed", 1, journal)
    self.assertEqual(worker.call_count, 1)
    saved = json.loads((self.root / "resumed/media_audit.json").read_text())
    self.assertEqual(saved["resumed_records"], 1)
    self.assertEqual(saved["files"][str(audio)]["sha256"], "new")

  def test_pilot_uses_fixed_train_validation_only_and_refuses_overwrite(self):
    rows, audit = self.candidate_fixture()
    kept, _ = ownership_candidate(rows, audit, 42, "balanced_independent")
    source = self.root / "fixed.csv"
    write_csv(source, kept)
    pilot(source, self.root / "pilot", 1, 1)
    self.assertEqual(Counter(p.split for p in read_pairs(self.root / "pilot/pairs.csv")), {"train": 1, "val": 1})
    original = {r["pair_id"]: r["split"] for r in kept}
    self.assertTrue(all(original[p.pair_id] == p.split for p in read_pairs(self.root / "pilot/pairs.csv")))
    with self.assertRaises(FileExistsError):
      pilot(source, self.root / "pilot", 1, 1)

  def test_existing_evaluation_accepts_other_dataset_with_same_encoder_contract(self):
    from projection.synthetic import synthetic_cache
    from projection.training import train
    from projection.evaluation import evaluate
    a, b = self.root / "dataset_a", self.root / "dataset_b"
    synthetic_cache(a, samples=9, input_dim=4)
    synthetic_cache(b, samples=12, input_dim=4)
    train(a / "images", a / "audio", self.root / "train_a", overrides={
        "training": {"epochs": 1}, "projection": {"hidden_dim": 4}})
    metrics = evaluate(self.root / "train_a/best.pt", b / "images", b / "audio", self.root / "eval_b")
    self.assertGreater(metrics["projection"]["count"], 0)
    self.assertIn("train_mean_baseline", metrics)


if __name__ == "__main__":
  unittest.main()
