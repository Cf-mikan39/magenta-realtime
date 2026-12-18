"""Local, self-contained blind copies. Private key lives outside public tree."""
import json
from pathlib import Path
import random
import shutil

from .direct_text_data import save, read, digest, identity
from .pilot_inputs import ROOT


def package(root, plan, manifests):
    public = root / "listening"
    key_path = root / "evaluation/blind_key.json"
    package_id = identity({"signature": plan["signature"], "blind_seed": plan["config"]["blind_seed"],
                           "clips": sorted((m["image_id"], m["method"], m["files"][m["wav"]]) for m in manifests),
                           "images": sorted((r["id"], r["image_sha256"]) for r in plan["selected"])})
    if key_path.exists():
        key = read(key_path)
        if key["signature"] != plan["signature"] or key["package_id"] != package_id:
            raise ValueError("Blind key signature mismatch")
        for name, sha in key["public_files"].items():
            if digest(public / name) != sha:
                raise ValueError("Existing blind package checksum mismatch")
        return key
    if public.exists():
        raise ValueError("Unsealed blind package exists; choose a new Run directory")
    if len(manifests) != plan["clip_count"]:
        raise ValueError("All planned clips must finish before blind packaging")
    public.mkdir(); (public / "assets").mkdir()
    rng = random.Random(plan["config"]["blind_seed"])
    view = {"package_id": package_id, "images": []}
    key = {"package_id": package_id, "signature": plan["signature"], "mode": plan["mode"],
           "images": {}, "clips": {}, "public_files": {}}
    images = list(plan["selected"]); rng.shuffle(images)
    for i, row in enumerate(images, 1):
        image_id = f"I{i:02d}"
        target = f"assets/{rng.getrandbits(128):032x}.png"
        # Re-encode pixels; no original filename/EXIF/music metadata in blind copies.
        from PIL import Image
        with Image.open(row["image_path"]) as image:
            rgb = image.convert("RGB")
            rgb.info.clear()
            rgb.save(public / target, format="PNG")
        key["images"][image_id] = row["id"]
        clips = [m for m in manifests if m["image_id"] == row["id"]]
        if len(clips) != len(plan["methods"]) or {c["method"] for c in clips} != set(plan["methods"]):
            raise ValueError("Missing/duplicate method for image")
        rng.shuffle(clips)
        record = {"image_id": image_id, "image": target, "clips": []}
        for j, clip in enumerate(clips, 1):
            clip_id = f"{image_id}-C{j}"
            filename = f"assets/{rng.getrandbits(128):032x}.wav"
            # Generated FLOAT WAVs contain no textual source metadata. Rewriting
            # through libsndfile drops any unexpected tags; samples stay exact.
            import numpy as np
            import soundfile as sf
            samples, rate = sf.read(root / clip["wav"], dtype="float32", always_2d=True)
            with (public / filename).open("xb") as f:
                sf.write(f, samples, rate, format="WAV", subtype="FLOAT")
            reread, rr = sf.read(public / filename, dtype="float32", always_2d=True)
            if rr != rate or not np.array_equal(reread, samples):
                raise ValueError("Blind audio sample copy mismatch")
            record["clips"].append({"blind_clip_id": clip_id, "audio": filename})
            key["clips"][clip_id] = {"image_id": image_id, "source_image_id": row["id"],
                                      "method": clip["method"], "wav": clip["wav"]}
        view["images"].append(record)
    template = (ROOT / "examples/pilot_listening/index.html").read_text(encoding="utf-8")
    data = json.dumps(view, ensure_ascii=False).replace("<", "\\u003c")
    with (public / "index.html").open("x", encoding="utf-8") as f:
        f.write(template.replace("__PILOT_DATA__", data))
    shutil.copyfile(ROOT / "examples/pilot_listening/app.js", public / "app.js")
    key["public_files"] = {str(p.relative_to(public)): digest(p) for p in public.rglob("*") if p.is_file()}
    save(key_path, key)
    return key
