"""Isolated persistent Torch worker. Never imports JAX or downloads weights."""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .config import absolute, digest, load


def shared_device(device, parent):
    if parent != os.getppid():
        raise RuntimeError("Projection parent changed")
    if device.startswith("cuda"):
        command = (Path('/proc') / str(parent) / 'cmdline').read_bytes()
        if b'jax_realtime_web_visual.py' not in command:
            raise RuntimeError("Shared GPU is restricted to the visual WebUI launcher")
        active = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
            capture_output=True, text=True, check=True, timeout=10)
        pids = {int(p.strip()) for p in active.stdout.splitlines() if p.strip()}
        if pids - {os.getpid(), parent}:
            raise RuntimeError("Other GPU processes are active. Unload Ollama models or stop other jobs before using Projection.")
    return device


def main():
    config = load(sys.argv[1])
    method = config['methods'][sys.argv[2]]
    parent = int(sys.argv[3])
    import projection.common
    projection.common.checked_device = lambda device: shared_device(device, parent)
    # Imports bind checked_device; install the restricted shared-GPU policy first.
    from projection.encoders import create_encoder, encoder_identity
    from projection.inference import ProjectionPredictor
    from projection.direct_text_training import TextPredictor
    import numpy as np
    with contextlib.redirect_stdout(sys.stderr):
        checkpoint = absolute(method['checkpoint'])
        if digest(checkpoint) != method['sha256']:
            raise ValueError('Projection checkpoint checksum mismatch')
        encoder = create_encoder(method['encoder'], absolute(
            config['image_weights'][method['encoder']]), config['device'])
        predictor = (ProjectionPredictor if method['space'] == 'musiccoca_audio'
                     else TextPredictor)(checkpoint, config['device'])
        cp = predictor.checkpoint if hasattr(predictor, 'checkpoint') else predictor.cp
        if cp['epoch'] != method['epoch'] or encoder_identity(
                encoder.metadata) != encoder_identity(cp['image_contract']):
            raise ValueError('Projection epoch or encoder contract mismatch')
    print(json.dumps({'ready': True, 'method': sys.argv[2]}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                features = encoder.encode([request['path']])
                value = (predictor.predict_features(features, encoder.metadata)[0]
                         if method['space'] == 'musiccoca_audio'
                         else predictor.predict(features)[0])
            value = np.asarray(value, np.float32)
            if value.shape != (768,) or not np.isfinite(value).all():
                raise ValueError('Invalid Projection output')
            print(json.dumps({'value': value.tolist(), 'space': method['space']}), flush=True)
        except Exception as exc:
            print(json.dumps({'error': type(exc).__name__}), flush=True)


if __name__ == '__main__':
    main()
