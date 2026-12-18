import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'evaluation/h1_quality/config.json'
METHODS = ('V1', 'V2', 'V3', 'D1', 'D2', 'D3', 'D4')
BACKENDS = ('muq', 'audiobox')


def absolute(path):
    return (ROOT / Path(path).expanduser()).resolve()


def python_path(path):
    # Keep the venv symlink: resolving it would select the base interpreter.
    return os.path.abspath(ROOT / Path(path).expanduser())


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def atomic(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'
    fd, name = tempfile.mkstemp(prefix='.tmp_', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        if immutable:
            try:
                os.link(name, path)
            except FileExistsError:
                if read(path) != value:
                    raise ValueError('Existing immutable artifact differs: ' + str(path))
        else:
            os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def config(path=DEFAULT):
    value = read(path)
    if value['schema'] != 'h1_quality_metrics_v1':
        raise ValueError('Unknown quality configuration')
    policy = value['audio']
    if (policy['seconds'] != 20 or policy['start_seconds'] != 0 or
        policy['gain'] != 0.125 or policy['resample'] != 'scipy_poly_kaiser5' or
        policy['muq_windows'] != [[0, 10], [10, 20]] or
        policy['sample_rates'] != {'muq': 24000, 'audiobox': 16000} or
        policy['max_model_input_peak'] != 1.0 or
        any(policy[key] is not False for key in ('clipping','padding','per_file_normalization'))):
        raise ValueError('Review a new protocol explicitly before changing preprocessing')
    if (value['statistics']['bootstrap_repetitions'] != 2000 or
        value['statistics']['confidence'] != .95 or value['statistics']['unit']!='annotation_group'):
        raise ValueError('Expected annotation-group bootstrap x2000')
    if set(value['backends'])!=set(BACKENDS) or value['runtime']['device']!='cuda':
        raise ValueError('Main uses the two pinned backends on CUDA; CPU is for synthetic smoke')
    if value['runtime']['seed']!=0 or not 1<=value['runtime']['batch_size']<=16:
        raise ValueError('Expected fixed seed=0 and batch_size in 1..16')
    output = absolute(value['output'])
    if output.parent != ROOT/'outputs/evaluation' or not output.name.startswith('h1_quality_'):
        raise ValueError('Use a separate outputs/evaluation/h1_quality_* output')
    return value


def source_pins():
    files = list((ROOT/'evaluation/h1_quality').glob('*.py'))
    files += [ROOT/'scripts/h1_quality_metrics.py', ROOT/'scripts/run_h1_quality_metrics.sh']
    return {str(p): digest(p) for p in files}
