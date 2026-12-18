"""Fixed float audio preparation. No clipping, adaptive gain or silent padding."""
import hashlib
import math
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from .common import digest


def sha_wave(value):
    return hashlib.sha256(np.ascontiguousarray(value, dtype='<f4').tobytes()).hexdigest()


def stats(value, rate):
    value = np.asarray(value)
    finite = np.isfinite(value)
    if not finite.all():
        raise ValueError('Nonfinite waveform')
    return {'frames': len(value), 'sample_rate': rate, 'seconds': len(value)/rate,
            'channels': value.shape[1] if value.ndim == 2 else 1,
            'peak': float(np.max(abs(value))),
            'rms': float(np.sqrt(np.mean(value.astype(np.float64)**2))),
            'abs_gt1_samples': int(np.sum(abs(value)>1)), 'nonfinite_samples': 0,
            'waveform_sha256': sha_wave(value)}


def from_array(value, rate, policy, backend):
    value = np.asarray(value, np.float32)
    if value.ndim != 2 or len(value) != 20*rate:
        raise ValueError('Expected precisely the first 20s in [samples,channels]')
    original = stats(value, rate)
    mono = value.astype(np.float64).mean(axis=1)*policy['gain']
    target = policy['sample_rates'][backend]
    factor = math.gcd(rate, target)
    resampled = resample_poly(mono, target//factor, rate//factor,
                              window=('kaiser', 5.0), padtype='constant').astype(np.float32)
    if len(resampled) != 20*target:
        raise ValueError('Unexpected resampled length; no crop/pad correction')
    audit = stats(resampled, target)
    if audit['peak'] > 1:
        raise ValueError('Model input exceeds [-1,1]; no limiter or adaptive attenuation')
    if backend == 'muq':
        windows = [resampled[:10*target].copy(), resampled[10*target:].copy()]
    else:
        windows = [resampled]
    return windows, {'original': original, 'model_input': audit,
                     'windows': [stats(w, target) for w in windows],
                     'gain': policy['gain'], 'padding': False,
                     'clip': False, 'per_file_normalization': False,
                     'resampling': 'scipy.signal.resample_poly Kaiser beta=5 padtype=constant'}


def prepare(row, policy, backend):
    path = row['path']
    if digest(path) != row['audio_sha']:
        raise ValueError('Input audio SHA mismatch: ' + row['sample_id'])
    with sf.SoundFile(path) as f:
        sr, channels, subtype = f.samplerate, f.channels, f.subtype
        header_frames = len(f)
        if header_frames < 20*sr:
            raise ValueError('Short audio; no padding')
        value = f.read(20*sr, dtype='float32', always_2d=True)
    if row['category'] == 'generated' and (sr, channels, subtype, header_frames) != (48000, 2, 'FLOAT', 960000):
        raise ValueError('Generated audio format changed')
    windows, audit = from_array(value, sr, policy, backend)
    audit.update(audio_sha256=row['audio_sha'], original_subtype=subtype,
                 original_header_frames=header_frames)
    return windows, audit


def synthetic():
    rate = 48000
    t = np.arange(20*rate, dtype=np.float64)/rate
    phase = np.where(t < 10, 440*t, 4400 + 880*(t-10))
    wave = (.2*np.sin(2*np.pi*phase)).astype(np.float32)
    return np.stack([wave, wave*.5], axis=1), rate
