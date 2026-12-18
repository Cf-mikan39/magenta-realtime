"""MUSE-VA audit/preparation; no Torch, model inference, audio or downloads."""

import ast
from collections import Counter, defaultdict
import csv
import functools
import hashlib
import json
from pathlib import Path
import re
import uuid

import numpy as np

SPACE = "musiccoca_text_raw"
SCHEMA = "museva_direct_text_v1"
POLICY = {"version": 1, "source": "music_tags", "variant": "full",
          "preprocess": "strip outer whitespace only; preserve order/case",
          "encoder": "lowercase; SentencePiece; SOS=1 + first127 body tokens; pad0 to128",
          "normalization": "none", "use_mapper": False}


def read(path):
  return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
  with Path(path).open("x", encoding="utf-8") as file:
    json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
    file.write("\n")


def digest(path):
  h = hashlib.sha256()
  with Path(path).open("rb") as file:
    for block in iter(lambda: file.read(1024 * 1024), b""):
      h.update(block)
  return h.hexdigest()


def identity(value):
  return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                   allow_nan=False).encode()).hexdigest()


def table(path, rows):
  rows = list(rows)
  if not rows:
    return
  keys = list(dict.fromkeys(k for row in rows for k in row))
  with Path(path).open("x", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)


def array(path, value):
  with Path(path).open("xb") as file:
    np.save(file, value, allow_pickle=False)


def metadata_rows(path):
  """Parquet fallback selects metadata columns: never read image/audio bytes."""
  path = Path(path)
  if path.suffix == ".jsonl":
    with path.open(encoding="utf-8") as file:
      return [json.loads(line) for line in file if line.strip()]
  if path.suffix == ".json":
    value = read(path)
    return value if isinstance(value, list) else value["rows"]
  if path.suffix == ".parquet":
    import pyarrow.parquet as pq
    columns = [c for c in pq.ParquetFile(path).schema_arrow.names if c not in ("audio", "image")]
    rows = pq.read_table(path, columns=columns).to_pylist()
    # Adapt only an already-extracted image path, not embedded Parquet bytes.
    for row in rows:
      if "image_path" in row:
        row["image"] = {"path": row.pop("image_path")}
    return rows
  raise ValueError("Expected JSONL / JSON / extracted-metadata Parquet")


def group_id(sample_id):
  if not isinstance(sample_id, str) or sample_id.count("__") != 1:
    raise ValueError("MUSE-VA id must be uuid__uuid")
  a, b = sample_id.split("__")
  uuid.UUID(a); uuid.UUID(b)
  return a


def image_path(root, split, row):
  root = Path(root).resolve()
  media = row.get("image")
  relative = media.get("path") if isinstance(media, dict) else media
  if not isinstance(relative, str) or Path(relative).is_absolute():
    raise ValueError("Expected an extracted relative image.path")
  path = (root / relative).resolve()
  expected = (root / split / "image").resolve()
  if expected not in path.parents or path.stem != row["id"] or not path.is_file():
    raise ValueError(f"Missing/unsafe/mismatched image for {row['id']}")
  return path


def text_value(row, field):
  text = row.get(field)
  if not isinstance(text, str) or not text.strip() or "\x00" in text:
    raise ValueError(f"Invalid {field}: {row.get('id')}")
  if field == "music_tags" and any(not t.strip() for t in text.split(",")):
    raise ValueError(f"Empty music tag: {row.get('id')}")
  return text.strip()


def instruments(value):
  if isinstance(value, str):
    value = ast.literal_eval(value)
  if not isinstance(value, list) or any(not isinstance(x, str) or not x.strip() for x in value):
    raise ValueError("Invalid structured instrument list")
  return [x.strip() for x in value]


@functools.lru_cache(maxsize=8)
def _instrument_pattern(vocabulary):
  return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(v) for v in vocabulary) + r")s?(?!\w)", re.I) if vocabulary else None


def reduced_tags(row, vocabulary):
  """Shared Train-derived instrument lexicon + BPM/key regex; preserve order.

  No image-specific selection, no per-image vocabulary fitting. Descriptors and
  genre remain; this reduces some specificity but does not certify visibility.
  """
  kept, removed = [], []
  pattern = _instrument_pattern(tuple(vocabulary))
  for tag in text_value(row, "music_tags").split(","):
    tag = tag.strip()
    bpm = re.search(r"\b\d+(?:\.\d+)?\s*bpm\b", tag, re.I)
    key = re.search(r"\b[a-g](?:[- ]?(?:flat|sharp)|[#♯♭])?\s+(?:major|minor)\b", tag, re.I)
    instrument = pattern.search(tag) if pattern is not None else None
    (removed if bpm or key or instrument else kept).append(tag)
  if not kept or any(not t for t in kept):
    raise ValueError("Reduced tags empty/invalid; inspect the shared rule")
  return ", ".join(kept), removed


def describe(values):
  a = np.asarray(values, dtype=np.float64)
  return {"mean": float(a.mean()), "median": float(np.median(a)), "min": float(a.min()),
          "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def text_stats(rows, field, tokenizer, vocabulary):
  texts = [reduced_tags(r, vocabulary)[0] if field == "reduced_tags" else text_value(r, field) for r in rows]
  lengths = [len(tokenizer.EncodeAsIds(t.lower())) for t in texts]
  counts = Counter(texts)
  groups = defaultdict(set)
  for row, text in zip(rows, texts):
    groups[text].add(group_id(row["id"]))
  return {"characters": describe([len(t) for t in texts]), "body_tokens": describe(lengths),
          "body_token_limit": 127, "truncated_count": sum(n > 127 for n in lengths),
          "truncated_fraction": sum(n > 127 for n in lengths) / len(rows),
          "unique_strings": len(counts), "duplicate_excess_rows": len(rows) - len(counts),
          "rows_sharing_a_string": sum(n for n in counts.values() if n > 1),
          "rows_sharing_fraction": sum(n for n in counts.values() if n > 1) / len(rows),
          "strings_with_multiple_groups": sum(len(v) > 1 for v in groups.values())}


def audit(root, tokenizer, expected_counts=None, verify_pixels=True):
  """Test metadata is used ONLY for ID/group/path inventory, never text stats."""
  root = Path(root).resolve()
  by_split, source, identifiers, group_splits, group_counts = {}, {}, set(), defaultdict(set), Counter()
  test_inventory = {}
  for split in ("train", "valid", "test"):
    path = root / split / "metadata.jsonl"
    rows = metadata_rows(path)
    if expected_counts and len(rows) != expected_counts[split]:
      raise ValueError(f"Unexpected {split} row count: {len(rows)}")
    if not rows:
      raise ValueError("Empty dataset split")
    source[split] = {"path": str(path), "sha256": digest(path), "count": len(rows)}
    for row in rows:
      gid = group_id(row["id"])
      if row["id"] in identifiers:
        raise ValueError("Duplicate sample id across splits")
      identifiers.add(row["id"])
      group_splits[gid].add(split)
      group_counts[gid] += 1
      image_path(root, split, row)
    if split == "test":
      test_inventory = {"count": len(rows), "groups": len({group_id(r['id']) for r in rows}),
                        "image_paths_checked": len(rows), "images_decoded": 0, "text_analyzed": 0}
    else:
      by_split[split] = rows
  if any(len(v) > 1 for v in group_splits.values()):
    raise ValueError("Annotation group leakage across public splits; no automatic resplit")
  if max(group_counts.values()) > 2:
    raise ValueError("Annotation group has >2 entries; inspect published ID convention")
  vocabulary = sorted({s.lower() for row in by_split["train"]
      for field in ("lead_instruments", "supporting_instruments") for s in instruments(row[field])})
  prepared, summaries, pixel_splits = [], {}, defaultdict(set)
  for split, rows in by_split.items():
    for row in rows:
      if type(row.get("consistency_result")) is not bool:
        raise ValueError("Missing/nonboolean consistency_result")
      for field in ("music_tags", "music_caption", "visual_caption"):
        text_value(row, field)
    stats = {field: text_stats(rows, field, tokenizer, vocabulary)
             for field in ("music_tags", "music_caption", "visual_caption", "reduced_tags")}
    tags = Counter(t.strip().lower() for row in rows for t in row["music_tags"].split(","))
    distributions = {field: dict(Counter(str(row[field]) for row in rows))
                     for field in ("genre", "emotion", "tempo", "key", "valence", "arousal")}
    for field in ("lead_instruments", "supporting_instruments"):
      distributions[field] = dict(Counter(i for row in rows for i in instruments(row[field])))
    byte_counts, pixel_counts = Counter(), Counter()
    for row in rows:
      path = image_path(root, split, row)
      byte_hash = digest(path)
      if verify_pixels:
        from PIL import Image
        with Image.open(path) as image:
          rgb = image.convert("RGB")
          pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
      else:
        pixel_hash = byte_hash
      pixel_splits[pixel_hash].add(split)
      byte_counts[byte_hash] += 1; pixel_counts[pixel_hash] += 1
      original, text = row["music_tags"], text_value(row, "music_tags")
      ids = tokenizer.EncodeAsIds(text.lower())
      teacher_key = identity([1, *ids[:127]])
      prepared.append({"id": row["id"], "group_id": group_id(row["id"]),
          "split": "val" if split == "valid" else "train", "image_path": str(path),
          "image_sha256": byte_hash, "image_key": pixel_hash, "source_text": original,
          "encoder_text": text, "teacher_key": teacher_key, "body_token_count": len(ids),
          "truncated": len(ids) > 127, "source_parquet": row.get("_source", {}).get("parquet"),
          "source_row": row.get("_source", {}).get("row"), "teacher_variant": "full"})
    summaries[split] = {"count": len(rows), "groups": len({group_id(r["id"]) for r in rows}),
        "consistency_false": sum(r["consistency_result"] is False for r in rows),
        "text": stats, "tag_types": len(tags), "tag_frequencies": dict(tags.most_common()),
        "attribute_frequencies": distributions,
        "byte_duplicate_excess": len(rows) - len(byte_counts),
        "pixel_duplicate_excess": len(rows) - len(pixel_counts),
        "full_tag_count": describe([len(r["music_tags"].split(",")) for r in rows]),
        "reduced_tag_count": describe([len(reduced_tags(r, vocabulary)[0].split(",")) for r in rows])}
  if any(len(v) > 1 for v in pixel_splits.values()):
    raise ValueError("Image content leakage between Train/Val; no automatic resplit")
  train_texts = {text_value(r, "music_tags") for r in by_split["train"]}
  valid_texts = {text_value(r, "music_tags") for r in by_split["valid"]}
  dataset = {"schema": SCHEMA, "dataset": "MUSE-VA", "dataset_root": str(root),
             "policy": POLICY, "policy_sha256": identity(POLICY),
             "sources": source, "rows": prepared, "test_used_for_training_or_evaluation": False}
  dataset["fingerprint"] = identity(dataset)
  report = {"schema": SCHEMA, "splits": summaries, "test_inventory_only": test_inventory,
            "annotation_group_cross_split": 0, "train_val_pixel_cross_split": 0,
            "annotation_group_size_histogram": dict(Counter(group_counts.values())),
            "train_val_full_tag_overlap": len(train_texts & valid_texts),
            "t2_rule": {"version": 1, "remove": "BPM, explicit major/minor keys, tags containing Train instrument lexicon (optional plural s)",
                        "instrument_lexicon_train_only": vocabulary, "order": "preserved", "used_for_training": False},
            "limits": ["No Test text analysis or image decoding/hash; Test used only for identifier/path inventory",
                       "Synthetic music attributes are not uniquely inferable from images"],
            "dataset_fingerprint": dataset["fingerprint"]}
  return dataset, report


def load_dataset(path):
  dataset = read(path)
  if (dataset.get("schema") != SCHEMA or dataset.get("policy") != POLICY or
      dataset.get("fingerprint") != identity({k: v for k, v in dataset.items() if k != "fingerprint"}) or
      any(r["split"] not in ("train", "val") for r in dataset["rows"])):
    raise ValueError("Invalid Direct-Text dataset contract / forbidden Test rows")
  return dataset
