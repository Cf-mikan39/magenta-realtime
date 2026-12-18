#!/usr/bin/env python3
"""Add matching Validation source recordings to the separate named page.

Reads metadata and WAV headers, copies the full source files byte for byte,
and updates only the named page. No model inference or audio processing.
"""
import argparse
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from projection.direct_text_data import read, digest, load_dataset
from scripts.museva_direct_text_phase2_pilot import verify_complete_run


def source_recordings(plan, key):
    """Match public Validation metadata by full image/sample ID, never position."""
    import soundfile as sf
    audit = (ROOT / plan["config"]["phase1"] / "dataset_audit/dataset.json").resolve()
    if digest(audit) != plan["sources"][str(audit)]:
        raise ValueError("Phase 1 dataset audit changed")
    dataset = load_dataset(audit)
    root = Path(dataset["dataset_root"]).resolve()
    metadata = root / "valid/metadata.jsonl"
    metadata_sha = digest(metadata)
    if metadata_sha != dataset["sources"]["valid"]["sha256"]:
        raise ValueError("Validation metadata changed since Phase 1")
    rows = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate Validation sample IDs")
    selected = {r["id"]: r for r in plan["selected"]}
    references = []
    for image_id, sample_id in key["images"].items():
        row, expected = by_id[sample_id], selected[sample_id]
        image = (root / row["image"]["path"]).resolve()
        if expected["split"] != "val" or image != Path(expected["image_path"]).resolve() or row["music_tags"] != expected["music_tags"]:
            raise ValueError("Image/annotation mismatch for reference recording")
        relative = row["audio"]["path"]
        if Path(relative).is_absolute():
            raise ValueError("Expected dataset-relative audio path")
        source = (root / relative).resolve()
        if (source.parent != root / "valid/audio" or source.stem != sample_id or
                source.suffix.lower() != ".wav" or not source.is_file()):
            raise ValueError("Reference must be the same sample's Validation WAV")
        if source.stat().st_size != row["audio"]["num_bytes"]:
            raise ValueError("Reference recording size differs from dataset metadata")
        info = sf.info(source)
        if info.frames < 1 or info.samplerate < 1 or info.channels < 1:
            raise ValueError("Invalid reference audio header")
        references.append({"image_id": image_id, "sample_id": sample_id, "split": "valid",
            "source": str(source), "source_sha256": digest(source), "metadata_sha256": metadata_sha,
            "file": f"reference_audio/{image_id}.wav", "frames": int(info.frames),
            "sample_rate": int(info.samplerate), "channels": int(info.channels),
            "seconds": float(info.duration), "subtype": info.subtype})
    return references


def reference_card(ref):
    player = escape(ref["image_id"] + "_museva_reference")
    return '\n'.join([
        '<article class="reference-audio" data-reference="museva">',
        '<h3>MUSE-VA 元音源（参考）</h3>',
        '<p class="info">データセットでこの画像と対応する音源です。</p>',
        f'<p class="info">{ref["seconds"]:.2f}秒 ／ {ref["sample_rate"]:,} Hz ／ {ref["channels"]} ch ／ 収録長のまま</p>',
        f'<audio id="{player}" controls preload="none" src="{escape(ref["file"])}"></audio>',
        f'<button data-restart="{player}" aria-label="{escape(ref["image_id"])}のMUSE-VA元音源を先頭から再生">先頭から再生</button>',
        '</article>\n'])


def atomic_text(path, text):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix="." + path.name + ".", delete=False) as f:
        f.write(text)
        temporary = f.name
    os.replace(temporary, path)


def add_references(run_dir, page_dir):
    plan, manifests, key = verify_complete_run(run_dir)
    if page_dir == run_dir / "listening" or run_dir / "listening" in page_dir.parents:
        raise ValueError("Reference audio may only be added to a separate named page")
    manifest_file = page_dir / "manifest.json"
    m = read(manifest_file)
    if m["source_signature"] != plan["signature"] or m["source_package_id"] != key["package_id"]:
        raise ValueError("Named page belongs to another Run")
    if digest(page_dir / "index.html") != m["index_sha256"]:
        raise ValueError("Named page changed since creation")
    for relative, sha in m["assets"].items():
        p = (page_dir / relative).resolve()
        if page_dir not in p.parents or digest(p) != sha:
            raise ValueError("Named page asset checksum/path mismatch")
    if m.get("reference_audio_count"):
        print("Reference audio already present and verified:", page_dir / "index.html")
        return
    refs = source_recordings(plan, key)
    html = (page_dir / "index.html").read_text(encoding="utf-8")
    for ref in refs:
        anchor = f'<section id="{escape(ref["image_id"])}">'
        if html.count(anchor) != 1:
            raise ValueError("Expected one named page section per image")
        start = html.index(anchor)
        stop = html.index('</section>', start)
        position = html.index('<div class="cards">', start)
        if position >= stop:
            raise ValueError("Cannot locate generated-method cards")
        html = html[:position] + reference_card(ref) + html[position:]
    css = '\n.reference-audio{border-top-color:#b78b27;background:#fffaf0;margin-bottom:18px;max-width:720px}\n'
    html = html.replace('</style>', css + '</style>', 1)
    old_count = f'<p>{len(plan["selected"])}画像・{len(manifests)}音声・各{plan["seconds"]:g}秒 ／ MRT2 Small・生成Seed 0</p>'
    new_count = f'<p>{len(plan["selected"])}画像・生成{len(manifests)}音声（各{plan["seconds"]:g}秒）＋MUSE-VA元音源{len(refs)}本 ／ MRT2 Small・生成Seed 0</p>'
    if old_count not in html:
        raise ValueError("Unexpected named page header")
    html = html.replace(old_count, new_count, 1)
    html = html.replace('<p>元の生成音声をそのまま再生します。評価スコアの入力は不要です。</p>',
        '<p>生成音声とMUSE-VAの元音源を、音量変換・切り出しをせずに再生します。評価スコアの入力は不要です。</p>', 1)
    reference_dir = page_dir / "reference_audio"
    if reference_dir.exists():
        raise FileExistsError("Unrecorded reference_audio folder exists; preserve it and use a fresh named page")
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    backup = run_dir / "listening_named_history" / tag
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(page_dir / "index.html", backup / "index.html")
    shutil.copyfile(manifest_file, backup / "manifest.json")
    reference_dir.mkdir()
    for ref in refs:
        target = page_dir / ref["file"]
        with Path(ref["source"]).open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if digest(target) != ref["source_sha256"]:
            raise ValueError("Reference WAV copy checksum mismatch")
        m["assets"][ref["file"]] = ref["source_sha256"]
    m.update(reference_audio=refs, reference_audio_count=len(refs), generated_audio_count=len(manifests),
             audio_count=len(manifests) + len(refs), updated=datetime.now(timezone.utc).isoformat(),
             previous_view_backup=str(backup), sample_processing="none; byte-exact independent copies; full-length references")
    atomic_text(page_dir / "index.html", html)
    m["index_sha256"] = digest(page_dir / "index.html")
    atomic_text(manifest_file, json.dumps(m, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print("Added", len(refs), "MUSE-VA reference recordings:", page_dir / "index.html")
    print("Previous page/manifest preserved:", backup)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", default="outputs/generation/museva_direct_text_phase2_01")
    p.add_argument("--page-dir", help="Existing named page directory; default: RUN/listening_named")
    args = p.parse_args()
    run_dir = (ROOT / args.run_dir).resolve()
    page_dir = (ROOT / args.page_dir).resolve() if args.page_dir else run_dir / "listening_named"
    add_references(run_dir, page_dir)


if __name__ == "__main__":
    main()
