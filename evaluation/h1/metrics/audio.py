"""Original FLOAT WAVs stay read-only; no implicit limiter or per-file gain."""
import hashlib
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from evaluation.h1.common import digest


def diagnostics(a, rate):
    a = np.asarray(a)
    good = np.isfinite(a)
    finite = a[good].astype(np.float64)
    return {'peak': float(np.max(abs(finite))) if finite.size else None,
            'rms': float(np.sqrt(np.mean(finite ** 2))) if finite.size else None,
            'seconds': len(a) / rate, 'sample_rate': rate, 'channels': a.shape[1] if a.ndim == 2 else 1,
            'nonfinite_samples': int((~good).sum()), 'abs_gt1_samples': int((abs(a) > 1).sum()),
            'abs_gt1_fraction': float(np.mean(abs(a) > 1)),
            'silent': bool(finite.size and np.sqrt(np.mean(finite ** 2)) < 1e-6)}


def waveform_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype='<f4').tobytes()).hexdigest()


def prepare(path, expected_sha, policy, target_rate):
    if digest(path) != expected_sha:
        raise ValueError('Original WAV SHA mismatch')
    # Read exactly the frozen interval, not the full reference music.
    with sf.SoundFile(path) as stream:
        sr = stream.samplerate
        header = {'seconds': len(stream) / sr, 'frames': len(stream), 'sample_rate': sr, 'channels': stream.channels}
        stream.seek(round(policy['start_seconds'] * sr))
        a = stream.read(round(policy['seconds'] * sr), dtype='float32', always_2d=True)
        subtype = stream.subtype
    if len(a) != round(policy['seconds'] * sr):
        raise ValueError('Short audio: no silent padding or replacement')
    original = diagnostics(a, sr)
    if original['nonfinite_samples']:
        raise ValueError('Nonfinite source: do not select a replacement')
    gain = float(policy['gain'])
    if not 0 < gain <= 1:
        raise ValueError('Expected one fixed attenuation for all Reference and Generated')
    mono = a.astype(np.float64).mean(axis=1) * gain
    g = math.gcd(sr, target_rate)
    b = resample_poly(mono, target_rate // g, sr // g, window=('kaiser', 5.0)).astype(np.float32)
    if not np.isfinite(b).all() or np.max(abs(b)) > policy['max_model_input_peak']:
        raise ValueError('Evaluation input exceeds frozen range; no implicit clipping or per-file scaling')
    return b, {'original_file_header': header, 'original_interval': original, 'original_sha': expected_sha, 'subtype': subtype,
               'evaluation_input': diagnostics(b, target_rate), 'evaluation_waveform_sha': waveform_sha(b),
               'gain': gain, 'normalization': 'fixed global scalar, no per-file loudness/peak normalization',
               'resampling': 'scipy.signal.resample_poly, Kaiser beta=5.0', 'policy': policy}
