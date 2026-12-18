"""MUSE-VA Direct-Audio contracts and static/explicit decode audits.

Importing this module never constructs a neural model. Test metadata is not read.
"""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np

from .direct_text_data import read, save, digest, identity, array, table, load_dataset
from .direct_text_cache import open_cache, valid_vectors

SCHEMA = "museva_direct_audio_v1"
SPACE = "musiccoca_audio"
POLICY = {"space": SPACE, "normalization": "raw", "mapper": False,
          "start_seconds": 0, "duration_seconds": 30, "hop_seconds": 10,
          "window_seconds": 10, "windows": 3, "pad_end": True,
          "mono_strategy": "average", "sample_rate": 16000,
          "decode": "soundfile.read default float64 -> Waveform float32",
          "order": "slice first30s at source rate -> channel mean float32 -> resampy default kaiser_best16k -> 3x160000",
          "pooling": "numpy.mean(raw float32 windows, axis=0); no L2"}


def audio_path(root, row):
    rel = row["audio"]["path"]
    if not isinstance(rel, str) or Path(rel).is_absolute():
        raise ValueError("Expected relative audio.path")
    split = "valid" if row["split"] == "val" else row["split"]
    if split not in ("train", "valid"):
        raise ValueError("Test/unknown split forbidden")
    path = (Path(root) / rel).resolve()
    if path.parent != (Path(root) / split / "audio").resolve() or path.stem != row["id"] or not path.is_file():
        raise ValueError("Missing/unsafe/ID-mismatched audio")
    return path


def static_audit(phase1, dataset_root, expected=(5004, 625), hash_audio=False, approved_exclusions=()):
    import soundfile as sf
    phase1, root = Path(phase1), Path(dataset_root).resolve()
    images = load_dataset(phase1 / "dataset_audit/dataset.json")
    if Path(images["dataset_root"]).resolve() != root:
        raise ValueError("Dataset root differs from Phase 1")
    original = {}
    for split in ("train", "valid"):
        path = root / split / "metadata.jsonl"
        if digest(path) != images["sources"][split]["sha256"]:
            raise ValueError("Source metadata changed since Phase 1")
        source = [read_line for read_line in map(__import__('json').loads, path.read_text().splitlines())]
        if len({r["id"] for r in source}) != len(source):
            raise ValueError("Duplicate source IDs")
        for r in source:
            original[r["id"]] = {**r, "split": "val" if split == "valid" else "train"}
    if tuple(sum(r["split"] == s for r in images["rows"]) for s in ("train", "val")) != tuple(expected):
        raise ValueError("Train/Val counts differ; no automatic resplitting")
    rows = []
    for i, img in enumerate(images["rows"]):
        src = original[img["id"]]
        if src["split"] != img["split"] or digest(img["image_path"]) != img["image_sha256"]:
            raise ValueError("Image/split changed since Phase 1")
        if (root / src["image"]["path"]).resolve() != Path(img["image_path"]).resolve():
            raise ValueError("Source image path mismatch")
        path = audio_path(root, src)
        info, stat = sf.info(path), path.stat()
        if stat.st_size != src["audio"]["num_bytes"] or info.frames < 1 or info.samplerate < 1:
            raise ValueError("Invalid audio header/size")
        rows.append({k: img[k] for k in ("id", "split", "group_id", "image_path", "image_sha256", "image_key")} | {
            "audio_path": str(path), "audio_size": stat.st_size, "audio_mtime_ns": stat.st_mtime_ns,
            "frames": int(info.frames), "sample_rate": int(info.samplerate), "channels": int(info.channels),
            "seconds": float(info.duration), "format": info.format, "subtype": info.subtype,
            "audio_sha256": digest(path) if hash_audio else None})
        if (i + 1) % 1000 == 0:
            print("Static pairs", i + 1, "/", len(images["rows"]), flush=True)
    train_groups = {r["group_id"] for r in rows if r["split"] == "train"}
    val_groups = {r["group_id"] for r in rows if r["split"] == "val"}
    if train_groups & val_groups:
        raise ValueError("Train/Val group leakage")
    inventory = rows
    short = {r["id"] for r in rows if r["frames"] < 30*r["sample_rate"]}
    excluded = []
    if approved_exclusions:
        if set(approved_exclusions) != short or any(r["split"] != "train" for r in rows if r["id"] in short):
            raise ValueError("Approved four short Train pairs differ from current short-audio inventory")
        excluded = [r for r in rows if r["id"] in short]
        rows = [r for r in rows if r["id"] not in short]
    data = {"schema": SCHEMA, "dataset": "MUSE-VA", "dataset_root": str(root),
            "image_dataset_path": str((phase1 / "dataset_audit/dataset.json").resolve()),
            "image_dataset_fingerprint": images["fingerprint"], "teacher_policy": POLICY, "rows": rows,
            "excluded_rows": excluded, "exclusion_reason": "user-approved removal of four <30s Train pairs; no resplit or waveform changes" if excluded else None}
    data["fingerprint"] = identity(data)
    summary = {"scope": "headers + image SHA; no audio waveform decoding or model inference",
        "image_dataset_fingerprint": images["fingerprint"], "dataset_fingerprint": data["fingerprint"],
        "counts": {s: sum(r["split"] == s for r in rows) for s in ("train", "val")},
        "source_counts": {s: sum(r["split"] == s for r in inventory) for s in ("train", "val")},
        "excluded_short_train_pairs": excluded,
        "group_overlap": 0, "test_files_read": 0, "audio_bytes": sum(r["audio_size"] for r in rows),
        "sample_rates": dict(Counter(str(r["sample_rate"]) for r in rows)),
        "channels": dict(Counter(str(r["channels"]) for r in rows)),
        "formats": dict(Counter(r["format"] + "/" + r["subtype"] for r in rows)),
        "duration_seconds": {k: float(fn([r["seconds"] for r in rows])) for k, fn in
                             (("min", np.min), ("mean", np.mean), ("median", np.median), ("max", np.max))},
        "under30_count": len(short),
        "active_under30_count": sum(r["frames"] < 30 * r["sample_rate"] for r in rows),
        "byte_duplicates": duplicates(rows, "audio_sha256") if hash_audio else None,
        "pending_run_checks": ["full decode", "finite/silent/quiet/overrange", "full SHA + PCM duplicates"]}
    return data, summary


def duplicates(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append({"id": r["id"], "split": r["split"], "group_id": r["group_id"]})
    return {"duplicate_excess": sum(len(g)-1 for g in groups.values()),
            "groups": [g for g in groups.values() if len(g) > 1],
            "cross_split_groups": sum(len({r['split'] for r in g}) > 1 for g in groups.values())}


def load_audio_dataset(path):
    d = read(path)
    if (d.get("schema") != SCHEMA or d.get("teacher_policy") != POLICY or
        d["fingerprint"] != identity({k: v for k, v in d.items() if k != "fingerprint"}) or
        any(r["split"] not in ("train", "val") for r in d["rows"])):
        raise ValueError("Invalid Audio dataset/schema/split/policy")
    return d


def image_features(dataset, phase1, kind):
    original = load_dataset(dataset["image_dataset_path"])
    exclude={r["id"] for r in dataset.get("excluded_rows",[])}
    selected=[r for r in original["rows"] if r["id"] not in exclude]
    if (original["fingerprint"] != dataset["image_dataset_fingerprint"] or
        [r["id"] for r in selected] != [r["id"] for r in dataset["rows"]] or
        any(any(x[k]!=y[k] for k in ('split','group_id','image_path','image_sha256','image_key'))
            for x,y in zip(selected,dataset['rows']))):
        raise ValueError("Image/Audio row order or split mismatch")
    values,manifest=open_cache(Path(phase1) / "caches" / kind, original, kind)
    if manifest.get('splits')!=[r['split'] for r in original['rows']]:
        raise ValueError('Image cache split metadata differs from Phase1')
    indices=[i for i,r in enumerate(original["rows"]) if r["id"] not in exclude]
    return values[indices],manifest


def decode_audit(dataset, output):
    """Full waveform diagnostics; called only by explicit --run (or synthetic tests)."""
    import soundfile as sf
    output.mkdir(parents=True, exist_ok=False)
    results, failures = [], []
    for index, row in enumerate(dataset["rows"]):
        try:
            stat = Path(row["audio_path"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (row["audio_size"], row["audio_mtime_ns"]):
                raise ValueError("Audio changed since static preflight")
            h = hashlib.sha256(str((row["sample_rate"], row["channels"])).encode())
            count = nonfinite = zeros = over = frames = 0; squared = peak = 0.
            for block in sf.blocks(row["audio_path"], blocksize=262144, dtype="float32", always_2d=True):
                h.update(block.tobytes()); frames += len(block); count += block.size
                nonfinite += int((~np.isfinite(block)).sum())
                a = block[np.isfinite(block)].astype(np.float64)
                squared += float(np.sum(a*a)); zeros += int(np.count_nonzero(a == 0))
                over += int(np.count_nonzero(abs(a) >= 1))
                if a.size: peak = max(peak, float(np.max(abs(a))))
            if frames != row["frames"]: raise ValueError("Decoded length differs from header")
            rms = float(np.sqrt(squared / max(1, count - nonfinite)))
            results.append({**row, "audio_sha256": digest(row["audio_path"]), "pcm_sha256": h.hexdigest(),
                "nonfinite": nonfinite, "rms": rms, "peak": peak, "silent": rms < 1e-6,
                "very_quiet": rms < 1e-5, "overrange_samples": over, "overrange_fraction": over/max(1,count),
                "exact_zero_fraction": zeros/max(1,count)})
        except Exception as exc:
            failures.append({"id": row["id"], "error": str(exc)})
        if (index + 1) % 100 == 0: print("Decoded audit", index+1, "/", len(dataset["rows"]), flush=True)
    byte_dup, pcm_dup = duplicates(results, "audio_sha256"), duplicates(results, "pcm_sha256")
    critical = bool(failures or any(r["nonfinite"] or r["silent"] or r["seconds"] < 30 for r in results) or
                    byte_dup["cross_split_groups"] or pcm_dup["cross_split_groups"])
    report = {"schema": SCHEMA, "status": "blocked" if critical else "passed", "failures": failures,
        "dataset_fingerprint": dataset["fingerprint"], "rows": results, "byte_duplicates": byte_dup,
        "pcm_duplicates": pcm_dup, "very_quiet_count": sum(r["very_quiet"] for r in results),
        "overrange_count": sum(r["overrange_samples"] > 0 for r in results),
        "normalization_or_exclusion": "none; critical problems stop before model inference"}
    save(output / "full.json", report)
    table(output / "samples.csv", results)
    if critical: raise ValueError("Audio audit blocked training; inspect audit/decode/full.json; no automatic correction")
    return report


def build_audio_cache(dataset, decoded, resources, output, model=None):
    from magenta_rt import audio, musiccoca
    if decoded["status"] != "passed" or decoded["dataset_fingerprint"] != dataset["fingerprint"]:
        raise ValueError("Passed full Audio audit required")
    if [(r['id'],r['split']) for r in decoded['rows']] != [(r['id'],r['split']) for r in dataset['rows']]:
        raise ValueError("Decoded audio row order differs from dataset")
    model = model or musiccoca.MusicCoCa(resource_dir=resources)
    output.mkdir(parents=True, exist_ok=False)
    values, windows, source_ids, memo = [], [], [], {}
    for i, row in enumerate(decoded["rows"]):
        key = row["audio_sha256"]
        if key not in memo:
            if digest(row["audio_path"]) != key: raise ValueError("Audio changed after full audit")
            waveform = audio.Waveform.from_file(row["audio_path"])
            if len(waveform) < 30 * waveform.sample_rate: raise ValueError("Short audio: no padding/looping allowed")
            chosen = waveform[:round(30 * waveform.sample_rate)]
            w = np.asarray(model.embed(chosen, pool_across_time=False, hop_length=10., pad_end=True, mono_strategy="average"))
            valid_vectors(w, 3, 768)
            memo[key] = w.copy()
        w = memo[key]; windows.append(w); values.append(np.mean(w, axis=0)); source_ids.append(key)
        if (i+1) % 100 == 0: print("Audio teachers", i+1, "/", len(decoded["rows"]), flush=True)
    values = valid_vectors(np.stack(values), len(dataset["rows"]), 768)
    array(output / "features.npy", values); array(output / "windows.npy", np.stack(windows))
    manifest = {"schema": SCHEMA, "space": SPACE, "normalization": "raw", "status": "complete",
        "dataset_fingerprint": dataset["fingerprint"], "ids": [r["id"] for r in decoded["rows"]],
        "splits": [r["split"] for r in decoded["rows"]], "audio_sha256": source_ids,
        "teacher_policy": POLICY, "norms": np.linalg.norm(values,axis=1).astype(float).tolist(),
        "rows": [{k:r[k] for k in ('id','split','audio_path','audio_sha256','seconds','sample_rate','channels')} for r in decoded['rows']],
        "synthetic": not isinstance(model, musiccoca.MusicCoCa),
        "assets": {n: digest(Path(resources)/n) for n in ("audio_preprocessor.tflite", "music_encoder.tflite", "pretrained_vector_quantizer.tflite")} if isinstance(model, musiccoca.MusicCoCa) else {"synthetic": True},
        "features_sha256": digest(output / "features.npy"), "windows_sha256": digest(output / "windows.npy")}
    manifest["fingerprint"] = identity(manifest); save(output / "manifest.json", manifest)
    return values, manifest


def open_audio_cache(dataset, root):
    root = Path(root); m = read(root / "manifest.json")
    if (m.get("schema") != SCHEMA or m.get("space") != SPACE or m.get("normalization") != "raw" or
        m.get("status") != "complete" or m["dataset_fingerprint"] != dataset["fingerprint"] or
        m["teacher_policy"] != POLICY or m["ids"] != [r["id"] for r in dataset["rows"]] or
        m["splits"] != [r["split"] for r in dataset["rows"]] or
        m["fingerprint"] != identity({k:v for k,v in m.items() if k!="fingerprint"})):
        raise ValueError("Wrong/incomplete Audio cache or row order/policy")
    for name in ("features", "windows"):
        if digest(root / (name+".npy")) != m[name+"_sha256"]: raise ValueError("Audio cache SHA mismatch")
    a = valid_vectors(np.load(root / "features.npy",allow_pickle=False),len(dataset["rows"]),768)
    w = np.load(root / "windows.npy",allow_pickle=False)
    if w.shape != (len(a),3,768) or w.dtype != np.float32 or not np.isfinite(w).all() or not np.array_equal(a,w.mean(axis=1)):
        raise ValueError("Teacher must equal arithmetic mean of 3 raw windows")
    return a,m
