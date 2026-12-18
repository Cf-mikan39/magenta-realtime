"""Read-only Art2Mus/EMID media audit and reproducible Projection CSV preparation.

No encoder/model import, download, cache extraction, or training is performed.
Run ``python -m projection.data_preparation --help`` in the Projection environment.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
import subprocess
import struct
import time

from .common import fingerprint, new_directory, read_json, sha256, write_csv, write_json
from .dataset import Pair, SPLITS, assign_splits, pairs_fingerprint, read_pairs


def csv_rows(path):
  import csv
  with Path(path).open(newline="", encoding="utf-8-sig") as file:
    return list(csv.DictReader(file))


def source_info(name):
  original = re.sub(r"___\d+(?=\.[^.]+$)", "", name)
  clip = Path(original).stem
  video = re.fullmatch(r"([A-Za-z0-9_-]{11})_(\d+)", clip)
  return original, clip, video.group(1) if video else ""


def load_art2mus(root):
  root = Path(root).resolve()
  table = read_json(root / "extra/image_audio_subset_df.json")
  if set(table) != {"Image", "Audio"} or set(table["Image"]) != set(table["Audio"]):
    raise ValueError("Expected official column-oriented Image/Audio JSON with matching row keys")
  rows = []
  for key in sorted(table["Image"], key=int):
    image = table["Image"][key]
    audio = PurePosixPath(table["Audio"][key])
    index = audio.parts.index("fma_large")
    relative = Path(*audio.parts[index + 1:])
    if Path(image).name != image or ".." in relative.parts:
      raise ValueError("Unexpected source media path")
    track = relative.stem
    pair = Pair("art2mus:pair:" + key, "art2mus:image:" + image,
        str(root / "images/imagesf2" / image), "art2mus:audio:" + track,
        str(root / "audio/fma_large" / relative), group_id="art2mus:track:" + track,
        duration_seconds=30., audio_source_id="art2mus:track:" + track, pooling="mean")
    rows.append({**asdict(pair), "dataset": "art2mus", "source_row": key,
        "source_image_filename": image, "source_audio_reference": str(audio),
        "image_artist_inferred": image.split("_", 1)[0],
        "source_clip_id": track, "youtube_id_inferred": "", "genre": "",
        "source_id_method": "FMA track filename; artist/recording identity unavailable"})
  return rows


def load_emid(root):
  root = Path(root).resolve()
  samples = csv_rows(root / "samples.csv")
  source = csv_rows(root / "EMID_data.csv")
  source_by_name = {r["Audio_Filename"]: r for r in source}
  if len(source_by_name) != len(source):
    raise ValueError("Duplicate source EMID filenames")
  by_id = {r["sample_id"]: r for r in samples}
  if len(by_id) != len(samples) or len(samples) != len(source):
    raise ValueError("EMID samples/source row count or sample IDs differ")
  originals = {r["Audio_Filename"] for r in source if r["is_original_clip"].lower() == "true"}
  for sample in samples:
    if any(sample[k] != v for k, v in source_by_name[sample["Audio_Filename"]].items()):
      raise ValueError("EMID samples annotations differ from original CSV")
    original, clip, video = source_info(sample["Audio_Filename"])
    expected = {"source_clip_id": clip, "youtube_id_inferred": video,
        "source_original_filename": original, "source_original_present": str(original in originals)}
    if any(sample[k] != v for k, v in expected.items()):
      raise ValueError("EMID source inference fields differ from documented filename rule")
  rows, seen = [], set()
  for index, row in enumerate(csv_rows(root / "pairs.csv")):
    sample = by_id[row["sample_id"]]
    slot = int(row["image_slot"])
    if slot not in (1, 2, 3) or (row["sample_id"], slot) in seen:
      raise ValueError("Invalid/duplicate EMID image slot")
    seen.add((row["sample_id"], slot))
    expected = {"audio_path": sample["audio_path"], "image_path": sample[f"image{slot}_path"],
        "source_clip_id": sample["source_clip_id"], "youtube_id_inferred": sample["youtube_id_inferred"],
        "image_tag": sample[f"Image{slot}_tag"], "image_text": sample[f"Image{slot}_text"]}
    if any(row[k] != v for k, v in expected.items()):
      raise ValueError("EMID pair/sample correspondence differs")
    clip, video = sample["source_clip_id"], sample["youtube_id_inferred"]
    pair = Pair(f"emid:pair:{sample['sample_id']}:{slot}", "emid:image:" + Path(row["image_path"]).name,
        str(root / row["image_path"]), "emid:audio:" + sample["sample_id"], str(root / row["audio_path"]),
        group_id="emid:clip:" + clip,
        audio_source_id="emid:youtube:" + video if video else "emid:clip:" + clip, pooling="mean")
    rows.append({**asdict(pair), "dataset": "emid", "source_row": index,
        "sample_id": sample["sample_id"], "source_audio_filename": sample["Audio_Filename"],
        "parquet_file": sample.get("parquet_file", ""), "parquet_row": sample.get("parquet_row", ""),
        "source_clip_id": clip, "youtube_id_inferred": video, "image_slot": slot,
        "image_tag": row["image_tag"], "genre": sample["genre"],
        "is_original_clip": sample["is_original_clip"],
        "source_original_filename": sample["source_original_filename"],
        "source_original_present": sample["source_original_present"],
        "source_id_method": "inferred from filename, not verified recording identity"})
  if len(rows) != 3 * len(samples):
    raise ValueError("Expected exactly three EMID image slots per audio sample")
  return rows


def as_pair(row):
  return Pair(**{key: row[key] for key in Pair.__dataclass_fields__})


def media_audit(item):
  path, kind = item
  file = Path(path)
  result = {"path": path, "kind": kind, "status": "error"}
  try:
    stat = file.stat()
    result.update(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha256(file))
    if stat.st_size == 0:
      result["error"] = "zero-byte media file"
      return result
    if kind == "image":
      from PIL import Image
      with Image.open(file) as image:
        image.load()
        rgb = image.convert("RGB")
        result.update(width=rgb.width, height=rgb.height,
            pixel_sha256=hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest())
    else:
      probe = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "a:0",
          "-show_entries", "stream=sample_rate,channels,codec_name:format=duration", "-of", "json", path],
          capture_output=True, text=True, check=True, timeout=60)
      info = json.loads(probe.stdout)
      stream = info["streams"][0]
      duration = float(info["format"]["duration"])
      if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Nonpositive/nonfinite duration")
      result.update(duration_seconds=duration, sample_rate=int(stream["sample_rate"]),
                    channels=int(stream["channels"]), codec=stream["codec_name"])
      # Decode all samples, with no output media written. Container metadata alone
      # is not a corruption check. Limit decoder threads and each file's runtime.
      decode = subprocess.run(["/usr/bin/ffmpeg", "-hide_banner", "-v", "error", "-xerror",
          "-err_detect", "explode", "-threads", "1", "-i", path, "-map", "0:a:0",
          "-vn", "-sn", "-dn", "-progress", "pipe:1", "-nostats", "-f", "null", "-"],
          capture_output=True, text=True, timeout=90)
      times = re.findall(r"^out_time_us=(\d+)$", decode.stdout, re.M)
      if decode.returncode or not times or int(times[-1]) <= 0 or decode.stderr.strip():
        result["error"] = "Full decode failed: " + (decode.stderr or "no decoded samples")[:1500]
        return result
      # FFmpeg null-mux progress can report the last packet's timestamp rather
      # than exact sample duration. Keep it as progress, not clip length.
      result["decode_progress_seconds"] = int(times[-1]) / 1e6
      result["full_decode_verified"] = True
    result["status"] = "ok"
  except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
    result["error"] = type(exc).__name__ + ": " + str(exc)[:1000]
  return result


def inventory(art_root, emid_root, output_dir, workers=4, resume_journal=None):
  if workers < 1 or workers > 8:
    raise ValueError("workers must be between 1 and 8")
  art, emid = load_art2mus(art_root), load_emid(emid_root)
  tasks = {}
  for row in art + emid:
    for kind in ("image", "audio"):
      tasks[row[kind + "_path"]] = kind
  started, results = time.perf_counter(), {}
  if resume_journal:
    lines = Path(resume_journal).read_text().splitlines()
    for index, line in enumerate(lines):
      try:
        record = json.loads(line)
      except json.JSONDecodeError:
        if index == len(lines) - 1:
          continue  # Interrupted, incomplete final journal entry only.
        raise
      path = Path(record["path"])
      if str(path) not in tasks or not path.is_file():
        continue
      stat = path.stat()
      if stat.st_size != record.get("bytes") or stat.st_mtime_ns != record.get("mtime_ns"):
        continue  # Changed files must be audited again.
      if "decoded_seconds" in record:
        record["decode_progress_seconds"] = record.pop("decoded_seconds")
      if record.get("bytes") == 0:
        record["error"] = "zero-byte media file"
      results[str(path)] = record
  root = new_directory(output_dir)
  resumed = len(results)
  with (root / "media_audit.jsonl").open("x") as journal, ThreadPoolExecutor(max_workers=workers) as pool:
    for record in results.values():
      journal.write(json.dumps(record, ensure_ascii=False) + "\n")
    pending = sorted((p, kind) for p, kind in tasks.items() if p not in results)
    for i, result in enumerate(pool.map(media_audit, pending), resumed + 1):
      results[result["path"]] = result
      journal.write(json.dumps(result, ensure_ascii=False) + "\n")
      if i % 250 == 0:
        journal.flush()
        print(f"media audit {i}/{len(tasks)} ({time.perf_counter()-started:.1f}s)", flush=True)
  write_json(root / "media_audit.json", {"schema": 1, "decoder": "FFmpeg 6.1.1; full decode -xerror -err_detect explode",
      "image_check": "Pillow full load, RGB pixel identity and byte SHA256", "files": results,
      "seconds": time.perf_counter() - started, "workers": workers,
      "resumed_records": resumed, "resume_journal": str(resume_journal) if resume_journal else None,
      "source_rows": {"art2mus": len(art), "emid": len(emid)}})
  return root


def components(pairs, hashes=None):
  """Mirror dataset.assign_splits equivalence relations, returning member indices."""
  parent = list(range(len(pairs)))
  def find(i):
    while parent[i] != i:
      parent[i] = parent[parent[i]]
      i = parent[i]
    return i
  seen = {}
  for i, pair in enumerate(pairs):
    keys = [(k, getattr(pair, k)) for k in ("image_id", "image_path", "audio_id", "audio_path")]
    keys += [("source", value) for value in (pair.group_id, pair.image_source_id, pair.audio_source_id) if value]
    if hashes:
      keys += [(kind + "_content", hashes[getattr(pair, kind + "_path")]) for kind in ("image", "audio")]
    for key in keys:
      if key in seen:
        parent[find(i)] = find(seen[key])
      else:
        seen[key] = i
  groups = defaultdict(list)
  for i in range(len(pairs)):
    groups[find(i)].append(i)
  return list(groups.values())


def component_summary(groups):
  sizes = sorted((len(g) for g in groups), reverse=True)
  return {"count": len(groups), "largest_pairs": sizes[0] if sizes else 0,
          "largest_fraction": sizes[0] / sum(sizes) if sizes else 0, "top_20_pair_counts": sizes[:20]}


def feature_key_audit(root):
  """Read safetensors headers only; no arrays or ML libraries are loaded."""
  table = read_json(Path(root) / "extra/image_audio_subset_df.json")
  result = {}
  for modality, filename, column in (("image", "images.safetensors", "Image"),
                                     ("audio", "audios.safetensors", "Audio")):
    path = Path(root) / "extra" / filename
    if not path.is_file():
      result[modality] = {"status": "not_present", "used_for_training": False}
      continue
    with path.open("rb") as file:
      size = struct.unpack("<Q", file.read(8))[0]
      if size > 100_000_000:
        raise ValueError("Unexpected safetensors header size")
      header = json.loads(file.read(size))
    keys = {PurePosixPath(k).name for k in header if k != "__metadata__"}
    expected = {PurePosixPath(k).name for k in table[column].values()}
    result[modality] = {"keys": len(header) - int("__metadata__" in header),
        "missing_correspondence_keys": sorted(expected - keys),
        "header_sha256": hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest(),
        "used_for_training": False, "note": "Reference ImageBind features; recompute both encoders and MusicCoCa"}
  return result


def distribution(values):
  import numpy as np
  if not values:
    return {"count": 0}
  return {"count": len(values), "min": min(values), "max": max(values),
      "mean": float(np.mean(values)), "quantiles": dict(zip(("p01", "p10", "p50", "p90", "p99"),
      np.quantile(values, [.01, .1, .5, .9, .99]).tolist()))}


def split_summary(rows):
  result = {}
  for split in SPLITS:
    selected = [r for r in rows if r["split"] == split]
    audios = {r["audio_id"]: r for r in selected}
    result[split] = {"pairs": len(selected), "images": len({r["image_id"] for r in selected}),
        "audios": len(audios), "source_clips": len({r["group_id"] for r in selected}),
        "inferred_videos": len({r.get("youtube_id_inferred") for r in selected if r.get("youtube_id_inferred")}),
        "genre_audio_counts": dict(Counter(r["genre"] for r in audios.values() if r.get("genre"))),
        "image_tag_pair_counts": dict(Counter(r["image_tag"] for r in selected if r.get("image_tag"))),
        "original_audio_counts": dict(Counter(r.get("is_original_clip", "unknown") for r in audios.values()))}
  return result


def leakage(rows, audit):
  kinds = ("image_id", "audio_id", "source", "image_bytes", "image_pixels", "audio_bytes")
  seen, conflicts = {k: {} for k in kinds}, {k: set() for k in kinds}
  for row in rows:
    image, audio = audit[row["image_path"]], audit[row["audio_path"]]
    keys = [("image_id", row["image_id"]), ("audio_id", row["audio_id"]),
            ("image_bytes", image["sha256"]), ("image_pixels", image["pixel_sha256"]),
            ("audio_bytes", audio["sha256"])]
    keys += [("source", row[k]) for k in ("group_id", "image_source_id", "audio_source_id") if row[k]]
    for kind, key in keys:
      prior = seen[kind].setdefault(key, row["split"])
      if prior != row["split"]:
        conflicts[kind].add(key)
  return {k: len(v) for k, v in conflicts.items()}


def weighted_group_split(pairs, ratios, seed, hashes=None):
  """Greedy row-balanced split of whole source components; no media similarity."""
  groups = components(pairs, hashes)
  rng = random.Random(seed)
  rng.shuffle(groups)
  groups.sort(key=len, reverse=True)
  counts = [0, 0, 0]
  targets = [len(pairs) * r / sum(ratios) for r in ratios]
  labels = {}
  for position, group in enumerate(groups):
    missing = [i for i, count in enumerate(counts) if count == 0]
    remaining = len(groups) - position
    choice = missing[0] if missing and remaining <= len(missing) else max(
        range(3), key=lambda i: targets[i] - counts[i])
    counts[choice] += len(group)
    for index in group:
      labels[index] = SPLITS[choice]
  return [replace(pair, split=labels[i]) for i, pair in enumerate(pairs)]


def ownership_candidate(rows, audit, seed, policy):
  # First split only audio/source/video components. Replace every image identity
  # with a per-edge placeholder so images cannot unite audio-side components.
  pairs = [replace(as_pair(r), image_id=r["pair_id"], image_path=r["pair_id"], image_source_id="") for r in rows]
  hashes = {r["pair_id"]: r["pair_id"] for r in rows}
  hashes.update({r["audio_path"]: audit[r["audio_path"]]["sha256"] for r in rows})
  ratios = [math.sqrt(v) for v in (.8, .1, .1)] if policy == "balanced_independent" else [.8, .1, .1]
  assigned = weighted_group_split(pairs, ratios, seed, hashes)
  by_image = defaultdict(Counter)
  for row, pair in zip(rows, assigned):
    by_image[audit[row["image_path"]]["pixel_sha256"]][pair.split] += 1
  owners = {}
  rng = random.Random(seed + 104729)
  for key, counts in sorted(by_image.items()):
    if policy == "majority":
      owners[key] = max(SPLITS, key=lambda split: counts[split])
    elif policy == "balanced_independent":
      owners[key] = rng.choices(SPLITS, weights=ratios)[0]
    elif policy == "exclusive_only":
      owners[key] = next(iter(counts)) if len(counts) == 1 else None
    else:
      raise ValueError("Unknown ownership policy")
  kept, excluded = [], []
  for row, pair in zip(rows, assigned):
    key = audit[row["image_path"]]["pixel_sha256"]
    if owners[key] == pair.split:
      kept.append({**row, "split": pair.split})
    else:
      excluded.append({"pair_id": row["pair_id"], "image_id": row["image_id"], "audio_id": row["audio_id"],
          "audio_side_split": pair.split, "image_owner_split": owners[key] or "shared_excluded",
          "reason": "image/source partition mismatch", "genre": row.get("genre", "")})
  return kept, excluded


def publish(root, name, rows, excluded, audit, status, seed):
  directory = new_directory(root / name)
  write_csv(directory / "pairs.csv", rows)
  if excluded:
    write_csv(directory / "excluded.csv", excluded)
  hashes = {p: m["sha256"] for p, m in audit.items() if m["status"] == "ok"}
  pairs = read_pairs(directory / "pairs.csv", require_files=True)
  checked = assign_splits(pairs, seed=seed, content_keys=hashes)
  if checked != pairs:
    raise ValueError("Fixed splits changed during Projection validation")
  overlap = leakage(rows, audit)
  if any(overlap.values()):
    raise ValueError("Cross-split leakage: " + str(overlap))
  report = {"status": status, "seed": seed, "pairs": len(rows), "excluded_pairs": len(excluded),
      "splits": split_summary(rows), "leakage": overlap,
      "retained_components": component_summary(components(pairs, hashes)),
      "pairs_fingerprint": pairs_fingerprint(pairs), "csv_sha256": sha256(directory / "pairs.csv"),
      "identity_limit": "Exact bytes/pixels and inferred source IDs checked; no acoustic or perceptual near-duplicate matching"}
  write_json(directory / "report.json", report)
  return report


def prepare(art_root, emid_root, audit_path, output_dir, seed=42):
  media = read_json(audit_path)["files"]
  art, emid = load_art2mus(art_root), load_emid(emid_root)
  for row in art + emid:
    for key in ("image_path", "audio_path"):
      record = media[row[key]]
      file = Path(row[key])
      if file.is_file():
        stat = file.stat()
        if stat.st_size != record.get("bytes") or stat.st_mtime_ns != record.get("mtime_ns"):
          raise ValueError("Media changed since audit: " + str(file))
      elif record["status"] == "ok":
        raise ValueError("Previously audited media is missing")
  root = new_directory(output_dir)
  reports, eligible = {}, {}
  for name, rows in (("art2mus", art), ("emid", emid)):
    valid, removed = [], []
    for row in rows:
      errors = [("zero-byte media file" if media[row[k]].get("bytes") == 0 else media[row[k]].get("error", "invalid"))
                for k in ("image_path", "audio_path") if media[row[k]]["status"] != "ok"]
      if errors:
        removed.append({"pair_id": row["pair_id"], "image_id": row["image_id"], "audio_id": row["audio_id"],
                        "reason": "; ".join(errors)})
      else:
        row = {**row, "image_source_id": "pixels:" + media[row["image_path"]]["pixel_sha256"]}
        valid.append(row)
    eligible[name] = valid
    if removed:
      write_csv(root / (name + "_invalid_pairs.csv"), removed)
    audio_files = {r["audio_path"] for r in rows}
    duration = [media[p]["duration_seconds"] for p in audio_files if "duration_seconds" in media[p]]
    hashes = {p: m["sha256"] for p, m in media.items() if m["status"] == "ok"}
    pairs = [as_pair(r) for r in valid]
    assigned = assign_splits(pairs, seed=seed, content_keys=hashes)
    all_rows = [{**r, "split": p.split} for r, p in zip(valid, assigned)]
    groups = components(pairs, hashes)
    summary = {"original_pairs": len(rows), "eligible_pairs": len(valid), "invalid_pairs": len(removed),
        "raw_metadata_components": component_summary(components([as_pair(r) for r in rows])),
        "raw_metadata_assign_splits": split_summary([{**r, "split": p.split} for r, p in
            zip(rows, assign_splits([as_pair(r) for r in rows], seed=seed))]),
        "unique_image_files": len({r["image_path"] for r in rows}), "unique_audio_files": len(audio_files),
        "independent_components": component_summary(groups), "existing_assign_splits": split_summary(all_rows),
        "duration_seconds": distribution(duration), "audio_under_10_seconds": sum(v < 10 for v in duration),
        "duration_source": "ffprobe container duration; FFmpeg progress timestamps are not exact sample durations",
        "source_clips": len({r["group_id"] for r in rows}),
        "videos_inferred": len({r["youtube_id_inferred"] for r in rows if r["youtube_id_inferred"]}),
        "audio_without_video_id": len({r["audio_id"] for r in rows if not r["youtube_id_inferred"]}),
        "full_decode_errors": sum(media[p]["status"] != "ok" for p in audio_files)}
    write_csv(root / (name + "_eligible.csv"), valid)
    write_csv(root / (name + "_components.csv"), [{"component": i, "pairs": len(g),
        "images": len({valid[j]["image_id"] for j in g}), "audios": len({valid[j]["audio_id"] for j in g})}
        for i, g in enumerate(sorted(groups, key=lambda g: (-len(g), g[0])))])
    if name == "art2mus":
      summary["reference_features"] = feature_key_audit(art_root)
      summary["pairing_bias"] = "Official 2024 Art2Mus ImageBind-selected pairs; potential ImageBind encoder advantage"
      summary["musician_artist_grouping"] = "FMA tracks.csv not available; only track ID and exact audio bytes protected"
      summary["inferred_image_artists"] = len({r["image_artist_inferred"] for r in valid})
      # Same protected components; row-balanced allocation preserves ~80/10/10
      # when byte/pixel duplicates make components unequal in size.
      split = weighted_group_split(pairs, (.8, .1, .1), seed, hashes)
      fixed = [{**r, "split": p.split} for r, p in zip(valid, split)]
      summary["prepared"] = publish(root, name, fixed, removed, media, "ready_fixed_split", seed)
    else:
      summary["status"] = "policy_selection_required; candidates are not an adopted common Test"
      summary["candidates"] = {}
      for policy in ("exclusive_only", "majority", "balanced_independent"):
        kept, dropped = ownership_candidate(valid, media, seed, policy)
        summary["candidates"][policy] = publish(root, "emid_" + policy, kept, dropped, media,
            "candidate_not_selected", seed)
      originals = [r for r in valid if r["is_original_clip"].lower() == "true"]
      summary["originals_only_components"] = component_summary(components([as_pair(r) for r in originals], hashes))
      summary["original_audio_count"] = len({r["audio_id"] for r in originals})
      summary["source_original_missing_audio_count"] = len({r["audio_id"] for r in valid if r["source_original_present"].lower() != "true"})
      summary["source_original_missing_clip_count"] = len({r["source_clip_id"] for r in valid if r["source_original_present"].lower() != "true"})
      summary["shared_relations"] = {}
      for key in ("image_id", "source_clip_id", "youtube_id_inferred"):
        values = defaultdict(set)
        for row in valid:
          if row.get(key):
            values[row[key]].add(row["audio_id"])
        summary["shared_relations"][key] = {"groups": len(values),
            "groups_with_multiple_audio": sum(len(v) > 1 for v in values.values()),
            "audio_memberships": sum(len(v) for v in values.values()),
            "maximum_audio_per_group": max(map(len, values.values())) if values else 0}
      source_groups = defaultdict(list)
      for row in valid:
        source_groups[row["source_clip_id"]].append(row)
      write_csv(root / "emid_source_groups.csv", [{"source_clip_id": clip,
          "audio_count": len({r["audio_id"] for r in members}),
          "youtube_ids": ";".join(sorted({r["youtube_id_inferred"] for r in members if r["youtube_id_inferred"]}))}
          for clip, members in sorted(source_groups.items())])
    reports[name] = summary
  # Detect exact shared material before future mixed/cross-dataset experiments.
  shared = {}
  for kind, identity in (("image", "sha256"), ("image", "pixel_sha256"), ("audio", "sha256")):
    sets = [{media[r[kind + "_path"]][identity] for r in eligible[n]} for n in ("art2mus", "emid")]
    shared[kind + "_" + identity] = sorted(sets[0] & sets[1])
  write_json(root / "cross_dataset_overlap.json", shared)
  write_json(root / "summary.json", {"seed": seed, "reports": reports,
      "media_audit": str(Path(audit_path).resolve()), "media_audit_sha256": sha256(audit_path),
      "source_metadata": {str(Path(p).resolve()): sha256(p) for p in (
          Path(art_root) / "extra/image_audio_subset_df.json", Path(emid_root) / "samples.csv",
          Path(emid_root) / "pairs.csv", Path(emid_root) / "EMID_data.csv")},
      "script_sha256": sha256(Path(__file__)), "cross_dataset_shared_content_counts": {k: len(v) for k, v in shared.items()}})
  return root


def pilot(csv_path, output_dir, train_pairs=64, val_pairs=16, seed=42):
  """Subsample fixed Train/Val labels for future timing checks; never read Test media."""
  if train_pairs < 1 or val_pairs < 1:
    raise ValueError("Pilot counts must be positive")
  rows = csv_rows(csv_path)
  rng = random.Random(seed)
  chosen = []
  for split, count in (("train", train_pairs), ("val", val_pairs)):
    subset = sorted((r for r in rows if r["split"] == split), key=lambda r: r["pair_id"])
    if len(subset) < count:
      raise ValueError(f"Not enough fixed {split} rows for this pilot")
    chosen.extend(rng.sample(subset, count))
  root = new_directory(output_dir)
  write_csv(root / "pairs.csv", chosen)
  # Recheck source/ID relations; original preparation already checked file hashes.
  assigned = read_pairs(root / "pairs.csv")
  if assign_splits(assigned) != assigned:
    raise ValueError("Pilot changed fixed source labels")
  write_json(root / "pilot.json", {"source_csv_sha256": sha256(csv_path), "seed": seed,
      "train_pairs": train_pairs, "val_pairs": val_pairs, "test_pairs": 0,
      "unique_images": len({r["image_id"] for r in chosen}),
      "unique_audio": len({r["audio_id"] for r in chosen}), "labels_changed": False,
      "purpose": "future timing and wiring only; not a selected research model"})
  return root


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("inventory", "prepare", "pilot"))
  parser.add_argument("--art2mus-root", type=Path)
  parser.add_argument("--emid-root", type=Path)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--media-audit", type=Path)
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--resume-journal", type=Path)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--csv", type=Path)
  parser.add_argument("--train-pairs", type=int, default=64)
  parser.add_argument("--val-pairs", type=int, default=16)
  args = parser.parse_args(argv)
  if args.stage == "prepare" and args.media_audit is None:
    parser.error("prepare requires --media-audit from the inventory stage")
  if args.stage == "pilot":
    if args.csv is None:
      parser.error("pilot requires --csv")
    root = pilot(args.csv, args.output_dir, args.train_pairs, args.val_pairs, args.seed)
  elif args.art2mus_root is None or args.emid_root is None:
    parser.error("inventory/prepare requires both --art2mus-root and --emid-root")
  elif args.stage == "inventory":
    root = inventory(args.art2mus_root, args.emid_root, args.output_dir, args.workers, args.resume_journal)
  else:
    root = prepare(args.art2mus_root, args.emid_root, args.media_audit, args.output_dir, args.seed)
  print("Saved:", root, flush=True)


if __name__ == "__main__":
  main()
