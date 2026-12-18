"""Explicit-run-only adapters around the existing MusicCoCa/JAX APIs."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import time
import uuid

import numpy as np

from .direct_text_data import save, read, digest, array
from .direct_text_cache import valid_vectors
from .direct_text_metrics import unit_rows
from .pilot_inputs import GENERATION, absolute


def now():
    return datetime.now(timezone.utc).isoformat()


def audio_diagnostics(samples, rate, frames):
    a = np.asarray(samples)
    if a.dtype != np.float32 or a.shape != (frames * 1920, 2) or rate != 48000:
        raise ValueError("MRT2 output must be float32[frames*1920,2] at 48000Hz")
    nonfinite = int((~np.isfinite(a)).sum())
    finite = a[np.isfinite(a)].astype(np.float64)
    peak = float(np.max(abs(finite))) if finite.size else None
    rms = float(np.sqrt(np.mean(finite ** 2))) if finite.size else None
    return {"sample_rate": rate, "channels": 2, "samples": len(a), "seconds": len(a) / rate,
            "peak": peak, "rms": rms, "nonfinite_samples": nonfinite,
            "silent": rms is not None and rms < 1e-6,
            "clipping_or_overrange": bool(finite.size and peak >= 1),
            "fraction_abs_ge_1": float(np.mean(abs(finite) >= 1)) if finite.size else None,
            "fraction_exact_zero": float(np.mean(a == 0)),
            "meaning": "signal diagnostics only; no semantic/music-quality judgement; no gain/normalization"}


def generate_independent(mrt, unit, tokens, frames, reserved_tokens):
    """Observe the unmodified generate path, including the block actually stepped.

    Wrappers return the original functions' exact results. They neither edit
    tokens/constants nor retain or reuse the donated JAX streaming state.
    Install only after constructor compilation, remove even after exceptions.
    """
    from magenta_rt.live_compat import mask_musiccoca_tail
    expected = mask_musiccoca_tail(np.asarray(tokens).tolist(), 6)
    capture = {"init_calls": 0, "streaming_steps": 0}
    originals = {name: getattr(mrt, name) for name in (
        "_build_conditioning", "_jit_init_state", "_jit_streaming_step")}
    # Preserve instance-vs-class method lookup exactly on restoration.
    prior = {name: mrt.__dict__.get(name) for name in originals}
    present = {name: name in mrt.__dict__ for name in originals}
    offset = reserved_tokens + 1
    def build(*args, **kwargs):
        block, constants = originals["_build_conditioning"](*args, **kwargs)
        if capture.get("positive") is not None:
            raise ValueError("Unexpected multiple conditioning builds")
        if list(args[0]) != expected or list(args[1]) != [-1] * 128 or list(args[2]) != [-1]:
            raise ValueError("Unexpected actual style mask/MIDI/drums")
        values = np.asarray(block.values).reshape(-1).tolist()
        if len(values) != 144 or values[:12] != [t + offset for t in expected] or values[12:141] != [offset - 1] * 129:
            raise ValueError("Actual positive conditioning block differs from standard path")
        neg = {}
        for name in ("musiccoca", "notes"):
            sequence = constants["classifier_free_guidance_negative_" + name]
            v = np.asarray(sequence.values).reshape(-1).tolist()
            want = [offset - 1] * 12 if name == "musiccoca" else values[:12]
            if v[:12] != want or v[12:] != values[12:]:
                raise ValueError("Unexpected actual CFG negative conditioning")
            neg[name] = v
        capture.update(positive=values, negative=neg, style_before_offset=expected,
                       mask_positions=list(range(6, 12)), mask_value=-1,
                       offset=offset, masked_reserved_value=offset - 1,
                       cfg_tokens=values[-3:],
                       constants={k: np.asarray(v).tolist() for k, v in constants.items()
                                  if not k.startswith("classifier_free_guidance_negative_")})
        return block, constants
    def init(*args, **kwargs):
        capture["init_calls"] += 1
        return originals["_jit_init_state"](*args, **kwargs)
    def step(params, block, constants, state):
        if np.asarray(block.values).reshape(-1).tolist() != capture.get("positive"):
            raise ValueError("Streaming step did not receive the recorded conditioning block")
        capture["streaming_steps"] += 1
        return originals["_jit_streaming_step"](params, block, constants, state)
    try:
        mrt._build_conditioning, mrt._jit_init_state, mrt._jit_streaming_step = build, init, step
        waveform, final_state = mrt.generate(style=unit.copy(), frames=frames, state=None,
                                            notes=[-1] * 128, drums=[-1])
        del final_state  # Never continue a previous clip or reuse donated buffers.
    finally:
        for name in originals:
            if present[name]:
                setattr(mrt, name, prior[name])
            else:
                delattr(mrt, name)
    if capture["init_calls"] != 1 or capture["streaming_steps"] != frames:
        raise ValueError("Fresh state/step count not confirmed")
    capture["initial_state"] = "state=None; original _jit_init_state called exactly once"
    return waveform, capture


def map_condition(music, raw, reference):
    valid_vectors(np.asarray(raw)[None], 1, 768)
    started = time.perf_counter()
    mapped_raw = music.map_text_embeddings(raw, seed=0, normalize=False)
    unit = music.map_text_embeddings(raw, seed=0, normalize=True)
    valid_vectors(mapped_raw[None], 1, 768); valid_vectors(unit[None], 1, 768)
    if not np.array_equal(unit, mapped_raw / np.linalg.norm(mapped_raw)):
        raise ValueError("Mapper Unit differs from existing per-vector float32 L2 rule")
    tokens = np.asarray(music.tokenize(unit))
    if tokens.shape != (12,) or tokens.dtype.kind not in "iu" or (tokens < 0).any() or (tokens > 1023).any():
        raise ValueError("Expected RVQ12 integers in 0..1023")
    if not np.allclose(unit, reference["mapper_unit"], atol=1e-6, rtol=1e-6) or not np.array_equal(tokens, reference["rvq12"]):
        raise ValueError("Fresh Mapper/RVQ disagrees with Phase 1 reference; do not silently change conditions")
    return mapped_raw, unit, tokens.astype(np.int32), time.perf_counter() - started


def verify_manifest(root, manifest, signature):
    if manifest.get("status") != "complete" or manifest.get("signature") != signature:
        raise ValueError("Incompatible/incomplete clip: use a new output directory")
    if not manifest.get("files"):
        raise ValueError("Empty artifact manifest")
    for relative, expected in manifest["files"].items():
        p = (root / relative).resolve()
        if root.resolve() not in p.parents or digest(p) != expected:
            raise ValueError("Completed clip checksum/path mismatch; preserve existing output")
    return manifest


def prepare_run(root, plan):
    """Exact resume only. Existing completed artifacts are never overwritten."""
    if root.exists():
        old = read(root / "config/plan.json")
        if old["signature"] != plan["signature"]:
            raise ValueError("Output collision/config/model/software mismatch: choose --output NEW_DIRECTORY")
        return
    root.mkdir(parents=True, exist_ok=False)
    for name in ("config", "selected_images", "embeddings", "rvq", "audio", "evaluation", "logs"):
        (root / name).mkdir()
    save(root / "config/plan.json", plan)
    save(root / "selected_images/selection.json", plan["selected"])
    for row in plan["selected"]:
        target = root / "selected_images" / (row["id"] + ".png")
        with target.open("xb") as out, Path(row["image_path"]).open("rb") as source:
            shutil.copyfileobj(source, out)
        if digest(target) != row["image_sha256"]:
            raise ValueError("Image copy checksum mismatch")


def verify_sources(plan):
    for path, expected in plan["sources"].items():
        if digest(path) != expected:
            raise ValueError("Input changed after preflight: " + path)


def generate_clips(root, plan, raw, references, choices, music, mrt, reserved_tokens):
    """Dependency-injected to allow complete synthetic testing without JAX."""
    import soundfile as sf
    manifests = []
    oracle_raw = raw["oracle"]
    for index, row in enumerate(plan["selected"]):
        oracle_unit, oracle_tokens = None, None
        for method in plan["methods"]:
            stem = f"{row['id']}_{method}_seed0"
            directory = root / "audio" / method
            directory.mkdir(exist_ok=True)
            completed = directory / (stem + ".json")
            if completed.exists():
                m = verify_manifest(root, read(completed), plan["signature"])
                if m["image_id"] != row["id"] or m["method"] != method:
                    raise ValueError("Clip identity mismatch")
                if method == "oracle":
                    oracle_unit = np.load(root / "embeddings" / (stem + "__mapper_unit.npy"), allow_pickle=False)
                    oracle_tokens = np.asarray(m["rvq12"], np.int32)
                manifests.append(m)
                print("REUSE", stem, flush=True)
                continue
            attempt = root / "logs" / (stem + "_" + uuid.uuid4().hex[:12])
            attempt.mkdir()
            save(attempt / "started.json", {"started": now(), "signature": plan["signature"],
                                          "image_id": row["id"], "method": method})
            try:
                r = raw[method][index]
                ref = {k: v[index] for k, v in references[method].items()}
                mapped_raw, unit, tokens, condition_seconds = map_condition(music, r, ref)
                if method == "oracle":
                    oracle_unit, oracle_tokens = unit, tokens
                if oracle_unit is None:
                    raise ValueError("Each image must prepare its actual Oracle condition first")
                if not np.array_equal(mrt.tokenize_style(unit), tokens):
                    raise ValueError("MRT2 style tokenizer disagrees with selected RVQ")
                started = time.perf_counter()
                wave, actual = generate_independent(mrt, unit, tokens, plan["frames"], reserved_tokens)
                seconds = time.perf_counter() - started
                samples = np.asarray(wave.samples)
                diagnostics = audio_diagnostics(samples, wave.sample_rate, plan["frames"])
                save(attempt / "audio_diagnostics.json", diagnostics)
                if diagnostics["nonfinite_samples"]:
                    raise ValueError("Nonfinite waveform: failure recorded; no replacement generation")
                names = {}
                for suffix, value, folder in (("text_raw", r, "embeddings"), ("mapper_raw", mapped_raw, "embeddings"),
                                               ("mapper_unit", unit, "embeddings"), ("rvq12", tokens, "rvq")):
                    name = f"{stem}__{suffix}.npy"
                    array(attempt / name, value)
                    names[f"{folder}/{name}"] = attempt / name
                wav = attempt / (stem + ".wav")
                with wav.open("xb") as f:
                    sf.write(f, samples, 48000, format="WAV", subtype="FLOAT")
                reread, rate = sf.read(wav, dtype="float32", always_2d=True)
                if rate != 48000 or not np.array_equal(samples, reread):
                    raise ValueError("FLOAT WAV roundtrip mismatch")
                wav_relative = f"audio/{method}/{stem}.wav"
                names[wav_relative] = wav
                if any((root / name).exists() for name in names):
                    raise ValueError("Unsealed partial output exists: preserve it and choose a new Run directory")
                m = {"status": "complete", "signature": plan["signature"], "image_id": row["id"],
                     "split": "val", "method": method, "teacher_type": "T1 canonical full music_tags, one string",
                     "projection_checkpoint": plan["checkpoints"].get(method),
                     "image_encoder": plan["checkpoints"].get(method.split("_")[0], {}).get("image_contract"),
                     "text_encoder": plan["text_contract"], "mapper_models": plan["mapper_models"],
                     "mapper_seed": 0, "mapper_normalization": "l2 per vector float32; API normalize=True",
                     "mrt2_generation_seed": 0, "mrt2_parameter_seed": 42,
                     "mrt2_checkpoint": str(absolute(plan["config"]["mrt2_checkpoint"])),
                     "mrt2_checkpoint_sha256": plan["sources"][str(absolute(plan["config"]["mrt2_checkpoint"]))],
                     "generation_parameters": GENERATION, "frames": plan["frames"], "state_reset": True,
                     "rvq6": tokens[:6].tolist(), "rvq12": tokens.tolist(), "actual_conditioning": actual,
                     "text_norm": float(np.linalg.norm(r.astype(np.float64))),
                     "text_cosine": float(unit_rows(r) @ unit_rows(oracle_raw[index])),
                     "mapper_unit_norm": float(np.linalg.norm(unit.astype(np.float64))),
                     "mapper_cosine": float(unit_rows(unit) @ unit_rows(oracle_unit)),
                     "rvq6_match": float(np.mean(tokens[:6] == oracle_tokens[:6])),
                     "rvq12_match": float(np.mean(tokens == oracle_tokens)),
                     "audio": diagnostics, "wav": wav_relative, "wav_subtype": "FLOAT", "gain": 1,
                     "condition_seconds": condition_seconds, "generation_seconds": seconds,
                     "timing_scope": "condition includes diagnostic Raw + official Unit Mapper calls + RVQ; generation includes API tokenization/block observation, excludes initialization and encoder/MLP",
                     "prototype_choice": choices.get(method, [None] * len(plan["selected"]))[index],
                     "environment": plan["environment"], "finished": now(), "attempt": str(attempt.relative_to(root)),
                     "files": {name: digest(source) for name, source in names.items()}}
                # No overwrite, manifest last: an interrupted publish is never a successful clip.
                for name, source in names.items():
                    with (root / name).open("xb") as out, source.open("rb") as f:
                        shutil.copyfileobj(f, out)
                verify_manifest(root, m, plan["signature"])
                save(completed, m)
                save(attempt / "complete.json", {"manifest": str(completed.relative_to(root)), "finished": now()})
                manifests.append(m)
                print("WAV", len(manifests), "/", plan["clip_count"], stem, flush=True)
            except BaseException as exc:
                import traceback
                save(attempt / "failed.json", {"status": "failed", "time": now(), "error": str(exc),
                                             "traceback": traceback.format_exc(), "automatic_retry": False})
                raise
    return manifests


def real_models(plan):
    # Only called behind --run / --smoke-run by the CLI.
    from scripts.musiccoca_audio_baseline import require_idle_gpu
    require_idle_gpu()
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    from magenta_rt import MagentaRT2Jax, musiccoca
    from magenta_rt.jax.system import NUM_RESERVED_TOKENS
    import jax
    music = musiccoca.MusicCoCa(resource_dir=absolute(plan["config"]["musiccoca"]))
    started = time.perf_counter()
    mrt = MagentaRT2Jax(style_model=music, checkpoint=str(absolute(plan["config"]["mrt2_checkpoint"])), **GENERATION)
    return music, mrt, NUM_RESERVED_TOKENS, {
        "initialization_seconds": time.perf_counter() - started,
        "jax_devices": [str(d) for d in jax.devices()], "jax_version": jax.__version__}
