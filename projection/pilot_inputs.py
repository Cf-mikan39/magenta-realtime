"""Phase 2 static preflight. No neural model construction or inference here."""
import ast
import csv
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np

from .direct_text_data import (SPACE, SCHEMA, read, digest, identity,
                               load_dataset, metadata_rows, instruments)
from .direct_text_cache import open_cache, valid_vectors
from .direct_text_metrics import unit_rows

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("oracle", "mean_text", "clip", "imagebind", "clip_prototype", "imagebind_prototype")
GENERATION = dict(size="mrt2_small", temperature=1.1, top_k=50,
                  cfg_musiccoca=1.6, cfg_notes=2.4, cfg_drums=4.0,
                  musiccoca_masked_tail_levels=6, num_cfgs=2, int16_outputs=False)


def absolute(path):
    return (ROOT / Path(path).expanduser()).resolve()


def select_images(metadata, val_rows, count, seed):
    """Metadata-only coverage sampling. Never accepts model evaluation values.

    Seeded group representatives; low/high/mid arousal on first three draws,
    then greedy coverage of emotion/genre/instruments/visual tags. Seeded
    ordering breaks ties. No reselection after predictions are read.
    """
    by_id = {r["id"]: r for r in metadata}
    if len(by_id) != len(metadata) or set(by_id) != {r["id"] for r in val_rows}:
        raise ValueError("Validation metadata/Phase 1 IDs differ")
    candidates = sorted(val_rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(candidates)
    unique = {}
    for r in candidates:
        if r["split"] != "val":
            raise ValueError("Only Val selection permitted")
        unique.setdefault(r["group_id"], r)
    candidates = list(unique.values())
    if not 3 <= count <= len(candidates):
        raise ValueError("Selection count must be 3..number of Val groups")
    def traits(r):
        m = by_id[r["id"]]
        arousal = float(m["arousal"])
        if not math.isfinite(arousal):
            raise ValueError("Nonfinite arousal")
        return {"emotion": {str(m["emotion"])}, "genre": {str(m["genre"])},
                "arousal": {"low" if arousal <= 3.5 else "high" if arousal >= 6.5 else "mid"},
                "instruments": set(instruments(m["lead_instruments"])),
                "visual_tags": {t.strip().lower() for t in m["visual_tags"].split(",") if t.strip()}}
    seen = {k: set() for k in traits(candidates[0])}
    weights = dict(emotion=20, genre=10, arousal=8, instruments=1, visual_tags=.1)
    selected = []
    for i in range(count):
        required = ("low", "high", "mid")[i] if i < 3 else None
        pool = [r for r in candidates if required is None or required in traits(r)["arousal"]]
        if not pool:
            raise ValueError("Required arousal stratum missing")
        def score(r):
            t = traits(r)
            return sum(weights[k] * len(t[k] - seen[k]) for k in seen)
        row = max(pool, key=score)
        t, s, m = traits(row), score(row), by_id[row["id"]]
        if m["music_tags"].strip() != row["encoder_text"]:
            raise ValueError("Canonical full tags changed since Phase 1")
        result = {**row, **{k: m[k] for k in ("genre", "emotion", "arousal", "tempo", "lead_instruments",
                   "music_tags", "music_caption", "visual_tags", "visual_caption")},
                  "selection_seed": seed,
                  "selection_reason": f"metadata coverage; required={required}; novelty_score={s:g}; seeded ties",
                  "arousal_bin": next(iter(t["arousal"]))}
        selected.append(result)
        for k in seen:
            seen[k].update(t[k])
        candidates.remove(row)
    return selected


def checkpoint_metadata(python, path):
    # Separate CPU process avoids importing Torch/NN/trainers/W&B into JAX.
    # weights_only=True deserializes local tensors, but constructs no model.
    script = '''import json,sys,torch
c=torch.load(sys.argv[1], map_location="cpu", weights_only=True)
k=("schema","output_space","dataset_fingerprint","text_contract","image_contract","cache_ids","config","epoch")
d={x:c[x] for x in k}
d["train_mean"]=c["train_mean"].cpu().tolist()
print(json.dumps(d,allow_nan=False))'''
    completed = subprocess.run([python, "-B", "-c", script, str(path)], check=True,
                               text=True, capture_output=True,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=120)
    return json.loads(completed.stdout)


def environment():
    # __init__ only installs the vendored Sequence Layers path, no JAX/model import.
    import magenta_rt  # noqa: F401
    import soundfile as sf
    if "FLOAT" not in sf.available_subtypes("WAV"):
        raise ValueError("libsndfile does not support FLOAT WAV")
    packages = ("numpy", "jax", "jaxlib", "flax", "safetensors", "ai-edge-litert", "soundfile", "Pillow")
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            raise ValueError(f"Missing package: {name}")
    for name in ("sequence_layers", "sentencepiece"):
        if importlib.util.find_spec(name) is None:
            raise ValueError(f"Missing module: {name}")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
    if gpu.returncode:
        raise ValueError("Cannot inventory NVIDIA GPU: " + gpu.stderr)
    return {"python": sys.version, "executable": sys.executable, "versions": versions,
            "libsndfile_version": sf.__libsndfile_version__,
            "gpu": gpu.stdout.strip(), "platform": sys.platform,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "xla_flags": os.environ.get("XLA_FLAGS"),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false (set before JAX import at execution)",
            "reproducibility": "fixed RNG/state; no guarantee of bit equality across devices/software"}


def preflight(config, mode="main"):
    """Verify saved predictions against immutable Phase 1 contracts and sources."""
    if config["mapper_seed"] != 0 or config["generation_seed"] != 0 or config["generation"] != GENERATION:
        raise ValueError("Pilot requires Mapper0, existing JAX generation RNG0, and live defaults")
    if type(config["generation_seed"]) is not int or type(config["mapper_seed"]) is not int:
        raise ValueError("Integer seeds required")
    if mode not in ("main", "smoke"):
        raise ValueError("Unknown execution mode")
    if any(type(config[k]) is not int for k in ("image_count", "selection_seed", "blind_seed")):
        raise ValueError("Integer image_count/selection_seed/blind_seed required")
    phase = absolute(config["phase1"])
    sources = {}
    def checked(path, expected=None):
        path = Path(path).resolve()
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"SHA mismatch: {path}")
        sources[str(path)] = actual
        return actual
    dataset = load_dataset(phase / "dataset_audit/dataset.json")
    checked(phase / "dataset_audit/dataset.json")
    rows = dataset["rows"]
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    vi = [i for i, r in enumerate(rows) if r["split"] == "val"]
    vr = [rows[i] for i in vi]
    if (len(train), len(vi)) != (5004, 625):
        raise ValueError("Expected published Train5004/Val625; no resplitting")
    if {rows[i]["group_id"] for i in train} & {r["group_id"] for r in vr}:
        raise ValueError("Train/Val annotation group leakage")
    metadata_path = Path(dataset["dataset_root"]) / "valid/metadata.jsonl"
    checked(metadata_path, dataset["sources"]["valid"]["sha256"])
    # Finalize selection BEFORE reading any method's evaluation metrics.
    selected = select_images(metadata_rows(metadata_path), vr, config["image_count"], config["selection_seed"])
    if mode == "smoke":
        selected = selected[:1]
    for row in selected:
        checked(row["image_path"], row["image_sha256"])
    caches, manifests = {}, {}
    for kind in ("text", "clip", "imagebind"):
        caches[kind], manifests[kind] = open_cache(phase / "caches" / kind, dataset, kind)
        checked(phase / "caches" / kind / "manifest.json")
        checked(phase / "caches" / kind / "features.npy", manifests[kind]["features_sha256"])
    mean = caches["text"][train].astype(np.float64).mean(0).astype(np.float32)
    tm_path, mm_path = phase / "evaluation/text/text_metrics.json", phase / "evaluation/mapper/mapper_metrics.json"
    checked(tm_path); checked(mm_path)
    tm, mm = read(tm_path), read(mm_path)
    if (tm["schema"] != SCHEMA or tm["output_space"] != SPACE or
        tm["dataset_fingerprint"] != dataset["fingerprint"] or
        tm["text_contract"] != manifests["text"]["contract"] or
        tm["text_cache_fingerprint"] != manifests["text"]["fingerprint"] or
        mm["dataset_fingerprint"] != dataset["fingerprint"] or mm["split"] != "val" or
        mm["mapper_seed"] != 0 or mm["rvq_input_space"] != "musiccoca_audio_mapper_unit" or
        mm["text_metrics_sha256"] != sources[str(tm_path.resolve())]):
        raise ValueError("Phase 1 evaluation contract mismatch")
    checked(phase / "evaluation/text/val_rows.json")
    if read(phase / "evaluation/text/val_rows.json") != vr:
        raise ValueError("Val array ID ordering mismatch")
    cp_info = {}
    python = os.path.abspath(ROOT / config["projection_python"])
    for kind in ("clip", "imagebind"):
        cp = tm["checkpoints"][kind]
        checked(cp["path"], cp["sha256"])
        c = checkpoint_metadata(python, cp["path"])
        if (c["schema"] != SCHEMA or c["output_space"] != SPACE or
            c["dataset_fingerprint"] != dataset["fingerprint"] or
            c["text_contract"] != manifests["text"]["contract"] or
            c["image_contract"] != manifests[kind]["contract"] or
            c["image_contract"] != cp["image_contract"] or
            c["config"] != cp["config"] or c["epoch"] != cp["epoch"] or
            c["config"]["training_output_normalization"] != "none" or
            c["cache_ids"] != {"text": manifests["text"]["fingerprint"], "image": manifests[kind]["fingerprint"]} or
            not np.array_equal(np.asarray(c["train_mean"], np.float32), mean)):
            raise ValueError("Best Text checkpoint/cache/Train mean mismatch")
        cp_info[kind] = cp
        contract = c["image_contract"]
        location = Path(contract["weights_location"])
        for asset in contract["weights"]:
            checked(location / asset["file"] if location.is_dir() else location, asset["sha256"])
    if manifests["text"]["contract"]["use_mapper"] is not False:
        raise ValueError("Teacher cache must be pre-Mapper Raw Text")
    musiccoca = absolute(config["musiccoca"])
    for filename, expected in {**tm["text_contract"]["assets"], **mm["models"]}.items():
        checked(musiccoca / filename, expected)
    checked(ROOT / "magenta_rt/musiccoca.py", tm["text_contract"]["implementation_sha256"])
    checked(absolute(config["mrt2_checkpoint"]), config["mrt2_checkpoint_sha256"])
    # Fail closed if the existing generator changes its fixed RNG contract.
    source = ast.parse((ROOT / "magenta_rt/jax/system.py").read_text())
    system = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "MagentaRT2System")
    compile_fn = next(n for n in system.body if isinstance(n, ast.FunctionDef) and n.name == "_compile")
    rngs = next(n.value for n in compile_fn.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "rngs" for t in n.targets))
    if (not isinstance(rngs, ast.Dict) or
        {ast.literal_eval(k): ast.unparse(v) for k, v in zip(rngs.keys, rngs.values)} !=
        {"params": "jax.random.PRNGKey(42)", "random": "jax.random.PRNGKey(0)"}):
        raise ValueError("Existing JAX RNG contract changed; review before generating")
    # Include the actual RNG/mask/decoder implementation in exact-reuse signature.
    for pattern in ("projection/pilot_*.py", "scripts/museva_direct_text_phase2_pilot.py",
                    "examples/pilot_listening/*", "magenta_rt/jax/*.py", "magenta_rt/live_compat.py",
                    "magenta_rt/audio.py", "magenta_rt/paths.py",
                    "magenta_rt/_vendor/sequence-layers/sequence_layers/jax/**/*.py"):
        for f in sorted(ROOT.glob(pattern)):
            if f.is_file():
                checked(f)
    raw, reference, choices = {}, {}, {}
    train_ids = {rows[i]["id"]: i for i in train}
    for method in METHODS:
        item = tm["splits"]["val"][method]
        if item["space"] != SPACE or item["normalization"] != "none":
            raise ValueError("Raw Text768 required")
        file = phase / "evaluation/text" / item["array"]
        checked(file, item["array_sha256"])
        raw[method] = valid_vectors(np.load(file, allow_pickle=False), len(vr), 768)
        reference[method] = {}
        for suffix, space, norm, width, dtype in (
            ("mapper_unit", "musiccoca_audio_mapper_unit", "l2 per vector", 768, np.float32),
            ("rvq12", "musiccoca_style_tokens_12", "not applicable", 12, np.int32)):
            file = phase / "evaluation/mapper" / f"{method}__{suffix}.npy"
            contract = read(file.with_suffix(".json")); checked(file.with_suffix(".json"))
            checked(file, contract["sha256"])
            a = np.load(file, allow_pickle=False)
            if (contract["ids"] != [r["id"] for r in vr] or contract["space"] != space or
                contract["mapper_seed"] != 0 or contract["normalization"] != norm or
                a.shape != (len(vr), width) or a.dtype != dtype or not np.isfinite(a).all()):
                raise ValueError("Phase 1 Mapper/RVQ artifact mismatch")
            if suffix == "rvq12" and ((a < 0).any() or (a > 1023).any()):
                raise ValueError("Invalid RVQ12 codes")
            if suffix == "mapper_unit" and not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-6):
                raise ValueError("Mapper reference not Unit")
            reference[method][suffix] = a
        if method.endswith("prototype"):
            file = phase / "evaluation/text" / f"val_{method}_choices.csv"
            checked(file)
            with file.open(newline="") as f:
                cs = list(csv.DictReader(f))
            if [c["query_id"] for c in cs] != [r["id"] for r in vr]:
                raise ValueError("Prototype query ordering mismatch")
            candidates = []
            for r, c in zip(vr, cs):
                j = train_ids.get(c["train_candidate_id"])
                if j is None or rows[j]["group_id"] == r["group_id"] or rows[j]["image_key"] == r["image_key"]:
                    raise ValueError("Prototype candidate must be a distinct Train sample")
                candidates.append(j)
            if not np.array_equal(raw[method], caches["text"][candidates]):
                raise ValueError("Prototype RawText is not chosen Train teacher")
            choices[method] = cs
    if not np.array_equal(raw["oracle"], caches["text"][vi]) or not np.array_equal(raw["mean_text"], np.broadcast_to(mean, raw["mean_text"].shape)):
        raise ValueError("Oracle/Train-only mean mismatch")
    positions = {r["id"]: i for i, r in enumerate(vr)}
    indices = [positions[r["id"]] for r in selected]
    # Re-check nearest-neighbour choice using saved image features only; no
    # encoder/MLP inference. Same Phase1 rule/tie order, Train-only gallery.
    from .direct_text_metrics import prototype
    for kind in ("clip", "imagebind"):
        m = kind + "_prototype"
        predicted, cs = prototype(caches[kind][train], caches["text"][train],
                                  [rows[i] for i in train], caches[kind][[vi[i] for i in indices]], selected)
        if (not np.array_equal(predicted, raw[m][indices]) or
            [c["train_candidate_id"] for c in cs] != [choices[m][i]["train_candidate_id"] for i in indices]):
            raise ValueError("Saved Prototype differs from Phase 1 Train-image nearest rule")
    # Attach diagnostics only AFTER immutable metadata-only selection.
    for row, i in zip(selected, indices):
        row["phase1_reference"] = {}
        for method in ("clip", "imagebind"):
            row["phase1_reference"][method] = {
                "text_cosine": float(unit_rows(raw[method][i]) @ unit_rows(raw["oracle"][i])),
                "mapper_cosine": float(unit_rows(reference[method]["mapper_unit"][i]) @ unit_rows(reference["oracle"]["mapper_unit"][i])),
                "rvq6_match": float(np.mean(reference[method]["rvq12"][i, :6] == reference["oracle"]["rvq12"][i, :6]))}
    seconds = config["smoke_seconds"] if mode == "smoke" else config["seconds"]
    if isinstance(seconds, bool) or not math.isfinite(seconds) or not 0 < seconds <= 60:
        raise ValueError("Duration must be finite, >0 and <=60 seconds")
    methods = ("oracle", "clip") if mode == "smoke" else METHODS
    env = environment()
    plan = {"schema": "museva_direct_text_phase2_v1", "mode": mode, "config": config,
            "selected": selected, "methods": list(methods), "frames": math.ceil(seconds * 25),
            "seconds": math.ceil(seconds * 25) / 25, "clip_count": len(selected) * len(methods),
            "sources": sources, "checkpoints": cp_info, "text_contract": tm["text_contract"],
            "mapper_models": mm["models"], "dataset_fingerprint": dataset["fingerprint"],
            "embedding_route": "validated immutable Phase 1 RawText predictions/teachers; no encoder/MLP rerun",
            "seed_contract": "unchanged _compile random PRNGKey(0); params PRNGKey(42); fresh state=None per clip",
            "environment": env}
    # Volatile memory usage is inventory only; software/runtime context pins reuse.
    reuse_env = {k: v for k, v in env.items() if k != "gpu"}
    reuse_env["gpu_hardware_driver"] = [",".join(line.split(",")[:3] + line.split(",")[-1:]) for line in env["gpu"].splitlines()]
    plan["signature"] = identity({**plan, "environment": reuse_env})
    return plan, {m: raw[m][indices] for m in methods}, {
        m: {s: a[indices] for s, a in reference[m].items()} for m in methods}, {
        m: [v[i] for i in indices] for m, v in choices.items()}
