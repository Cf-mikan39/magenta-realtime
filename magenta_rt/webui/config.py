"""Server-owned model paths; browser messages only select catalog keys."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs/webui/visual.json"
DIRECT = {
    "D1": ("clip", "musiccoca_audio"),
    "D2": ("imagebind", "musiccoca_audio"),
    "D3": ("clip", "musiccoca_text_raw"),
    "D4": ("imagebind", "musiccoca_text_raw"),
}


def absolute(path):
    return (ROOT / Path(path).expanduser()).resolve()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path=DEFAULT):
    config = json.loads(Path(path).read_text())
    if config.get("schema") != "mrt2_webui_visual_v1":
        raise ValueError("Unsupported WebUI visual configuration")
    if set(config["methods"]) != set(DIRECT):
        raise ValueError("Configure exactly D1, D2, D3, D4")
    if config["device"] not in ("cpu", "cuda", "cuda:0"):
        raise ValueError("Use cpu, cuda or cuda:0")
    for key, (encoder, space) in DIRECT.items():
        method = config["methods"][key]
        if (method["encoder"], method["space"]) != (encoder, space):
            raise ValueError("Projection encoder/space mismatch: " + key)
        if len(method["sha256"]) != 64:
            raise ValueError("Checkpoint SHA256 is required")
    for key in ("load_timeout_seconds", "inference_timeout_seconds"):
        if not 1 <= config[key] <= 600:
            raise ValueError("Invalid timeout: " + key)
    return config
