#!/usr/bin/env python3
"""AGENTS22: official assets, isolated environment, artificial-only smoke tests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.h1.common import absolute, atomic, digest, read

MODELS = ROOT.parent / 'models/h1_audio_metrics'
ENV = ROOT.parent / '.venv-h1-metrics'
MANIFESTS = MODELS / 'manifests'
CONFIG = ROOT / 'evaluation/h1/metrics/configs/audio_metrics.json'
PASST_COMMIT = '0198803b474a50728b687459c31b0d6dcdefe807'
PYTHON311 = '/home/usrs/ogata.kai.r5/.local/share/uv/python/cpython-3.11.14-linux-x86_64-gnu/bin/python3.11'


def run(cmd, **kwargs):
    print('RUN', ' '.join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), check=True, **kwargs)


def cache_env(offline=False):
    env = dict(os.environ)
    for key, folder in [('HF_HOME', 'huggingface'), ('TORCH_HOME', 'torch'), ('MPLCONFIGDIR', 'matplotlib'), ('UV_CACHE_DIR', 'uv')]:
        path = MODELS / 'cache' / folder
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled', WANDB_DISABLED='true', PYTHONDONTWRITEBYTECODE='1')
    if offline:
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    return env


def plan():
    config = read(CONFIG)
    entries = []
    subfolders = {'effnet': 'discogs_effnet', 'genre': 'genre', 'instrument': 'instrument', 'mood': 'moodtheme', 'musicnn': 'msd_musicnn', 'va': 'deam'}
    for backend, spec in config['models'].items():
        for key, asset in spec['assets'].items():
            if backend == 'vggish':
                dest = MODELS / 'vggish' / Path(asset['path']).name
            elif backend.startswith('essentia'):
                dest = MODELS / 'essentia' / subfolders[key] / Path(asset['url']).name
            elif backend == 'clap_music':
                dest = MODELS / 'laion_clap/checkpoints' / Path(asset['url']).name
            else:
                dest = MODELS / 'passt' / Path(asset['url']).name
            entries.append({'backend': backend, 'key': key, 'url': asset['url'], 'destination': str(dest),
                            'sha256': asset.get('sha256'), 'size': asset.get('bytes'), 'license': asset['license'], 'reuse': backend == 'vggish'})
    return {'model_directory': str(MODELS), 'environment': str(ENV), 'python': PYTHON311, 'models': entries,
            'additional_assets': 'Official Essentia JSON + RoBERTa config/tokenizer + BERT/BART import tokenizers (no language-model weights); PaSST source tag0.0.19',
            'scope': 'No Validation Pilot, Test analysis, freeze or music generation'}


def download(url, dest, expected=None, size=None):
    """Atomic complete download; trusted existing artifacts are never rewritten."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = MANIFESTS / 'downloads.json'
    ledger = read(ledger_path) if ledger_path.exists() else {}
    prior = ledger.get(str(dest))
    if dest.is_file():
        actual = digest(dest)
        trusted = expected or (prior or {}).get('sha256')
        if trusted and actual == trusted and (not size or dest.stat().st_size == size):
            print('REUSE', dest.name, flush=True)
            return prior or {'source_url': url, 'local_path': str(dest), 'file_size': dest.stat().st_size, 'sha256': actual, 'download_status': 'verified_existing'}
        raise ValueError('Existing unverified/corrupt file preserved; inspect before recovery: ' + str(dest))
    temp = dest.with_name(dest.name + '.part.' + uuid.uuid4().hex)
    print('DOWNLOAD', dest.name, flush=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'H1-research-asset-setup/1'})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=120) as response, temp.open('xb') as f:
        declared = response.headers.get('Content-Length')
        count = 0
        while True:
            chunk = response.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk); count += len(chunk)
        if declared and count != int(declared):
            raise ValueError('Incomplete download: ' + dest.name)
    if size and count != size:
        raise ValueError('Official size mismatch: ' + dest.name)
    sha = digest(temp)
    if expected and sha != expected:
        raise ValueError('Official checksum mismatch: ' + dest.name)
    if temp.stat().st_size < 1024 and temp.read_bytes().startswith(b'version https://git-lfs'):
        raise ValueError('LFS pointer is not a model')
    if dest.exists():
        raise FileExistsError('Destination appeared during download')
    os.replace(temp, dest)
    record = {'source_url': url, 'local_path': str(dest), 'file_size': count, 'sha256': sha,
              'download_status': 'complete', 'seconds': time.monotonic() - started,
              'checksum_basis': 'official expected hash' if expected else 'locally computed; verified by subsequent strict load'}
    ledger[str(dest)] = record; atomic(ledger_path, ledger)
    return record


def install_models():
    MODELS.mkdir(parents=True, exist_ok=True)
    MANIFESTS.mkdir(exist_ok=True)
    c = read(CONFIG)
    inventory = read(ROOT / 'evaluation/h1/metrics/metadata/asset_inventory.json')
    old = read(MANIFESTS / 'assets.json') if (MANIFESTS / 'assets.json').exists() else {}
    old_by_task = {r['task']: r for r in old.get('models', [])}
    assets = []
    for item in plan()['models']:
        dest = Path(item['destination'])
        if item['reuse']:
            original = Path(c['models']['vggish']['assets']['checkpoint']['path']).resolve()
            if digest(original) != item['sha256']:
                raise ValueError('Preexisting VGGish checksum changed')
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists(): dest.symlink_to(original)
            if dest.resolve() != original: raise ValueError('Unexpected VGGish symlink target')
            source = Path(c['models']['vggish']['source_directory']).resolve()
            link = MODELS / 'vggish/source'
            if not link.exists(): link.symlink_to(source, target_is_directory=True)
            if link.resolve() != source: raise ValueError('Unexpected VGGish source symlink')
            c['models']['vggish']['source_directory'] = str(link)
            record = {'source_url': item['url'], 'local_path': str(dest), 'symlink_target': str(original),
                      'file_size': dest.stat().st_size, 'sha256': digest(dest), 'download_status': 'reused_symlink'}
        else:
            size = item['size']
            if item['key'] in inventory and 'bytes' in inventory[item['key']]: size = inventory[item['key']]['bytes']
            if item['backend'] == 'passt': size = 344665734
            record = download(item['url'], dest, item['sha256'], size)
        c['models'][item['backend']]['assets'][item['key']].update(path=str(dest), sha256=record['sha256'], bytes=record['file_size'])
        task = item['backend'] + '/' + item['key']
        prior = old_by_task.get(task, {})
        same = prior.get('sha256') == record['sha256']
        assets.append(record | {'model_name': dest.name, 'task': task, 'filename': dest.name,
                     'license': item['license'], 'load_status': prior.get('load_status', 'not_run') if same else 'not_run',
                     'inference_status': prior.get('inference_status', 'not_run') if same else 'not_run',
                     'smoke_result': prior.get('smoke_result') if same else None})
        if item['backend'].startswith('essentia'):
            meta = download(item['url'][:-3] + '.json', dest.with_suffix('.json'))
            saved = ROOT / 'evaluation/h1/metrics/metadata' / (item['key'] + '.json')
            if digest(saved) != meta['sha256']: raise ValueError('Official Essentia metadata changed; do not silently change evaluation labels/tensors')
    # Snapshot the official tokenizer/config repo revision and only small files.
    hf_path = MANIFESTS / 'roberta_revision.json'
    if hf_path.exists(): hf = read(hf_path)
    else:
        with urllib.request.urlopen('https://huggingface.co/api/models/FacebookAI/roberta-base', timeout=60) as r: hf = json.load(r)
        atomic(hf_path, {'sha': hf['sha'], 'source': 'FacebookAI/roberta-base'})
    directory = MODELS / 'laion_clap/tokenizer'
    hashes = {}
    for name in ('config.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
        record = download('https://huggingface.co/FacebookAI/roberta-base/resolve/' + hf['sha'] + '/' + name, directory / name)
        hashes[name] = record['sha256']
    c['models']['clap_music'].update(tokenizer_directory=str(directory), tokenizer_sha256_files=hashes)
    # CLAP 1.1.7 instantiates these UNUSED tokenizers during module import.
    # Only tokenizer/config files are fetched; no BERT/BART model weights.
    auxiliary = {}
    for name, repo, files in [('bert', 'google-bert/bert-base-uncased', ('config.json', 'tokenizer_config.json', 'vocab.txt')),
                              ('bart', 'facebook/bart-base', ('config.json', 'vocab.json', 'merges.txt'))]:
        revision_file = MANIFESTS / (name + '_revision.json')
        if revision_file.exists(): revision = read(revision_file)['sha']
        else:
            with urllib.request.urlopen('https://huggingface.co/api/models/' + repo, timeout=60) as r: revision = json.load(r)['sha']
            atomic(revision_file, {'sha': revision, 'source': repo})
        local = MODELS / 'laion_clap/import_tokenizers' / name
        checks = {}
        for file in files:
            value = download('https://huggingface.co/' + repo + '/resolve/' + revision + '/' + file, local / file)
            checks[file] = value['sha256']
        auxiliary[name] = {'directory': str(local), 'sha256_files': checks, 'repository': repo, 'revision': revision,
                           'purpose': 'CLAP import-time tokenizer only; not the music Text Encoder'}
    c['models']['clap_music']['auxiliary_tokenizers'] = auxiliary
    source = MODELS / 'passt/source'
    if not source.exists(): run(['git', 'clone', '--depth', '1', '--branch', '0.0.19', 'https://github.com/kkoutini/passt_hear21.git', source])
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != PASST_COMMIT: raise ValueError('PaSST source commit mismatch')
    atomic(MANIFESTS / 'passt_source.json', {'repository': 'https://github.com/kkoutini/passt_hear21', 'tag': '0.0.19', 'commit': commit,
           'license': 'Apache-2.0 per official setup.py', 'files': {str(p.relative_to(source)): digest(p) for p in source.rglob('*.py')}})
    # Update only asset/environment fields. Evaluation rules stay unchanged.
    c['python'] = str(ENV / 'bin/python')
    c['runtime_environment'] = {key: value for key, value in cache_env(offline=True).items() if key in
        ('HF_HOME', 'TORCH_HOME', 'MPLCONFIGDIR', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
         'TOKENIZERS_PARALLELISM', 'WANDB_MODE', 'WANDB_DISABLED', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'PYTHONDONTWRITEBYTECODE')}
    atomic(CONFIG, c)
    atomic(MANIFESTS / 'assets.json', {'models': assets, 'scope': plan()['scope']})
    inventory['installed_assets'] = assets
    atomic(ROOT / 'evaluation/h1/metrics/metadata/asset_inventory.json', inventory)
    return c


def install_environment():
    env = cache_env()
    fresh = not ENV.exists()
    if fresh:
        run(['uv', 'venv', '--python', PYTHON311, '--seed', ENV], env=env)
        atomic(ENV / '.h1-managed.json', {'purpose': 'AGENTS22 evaluation only', 'python': PYTHON311})
    if not (ENV / '.h1-managed.json').exists(): raise ValueError('Existing unmanaged environment preserved')
    python = ENV / 'bin/python'
    complete = MANIFESTS / 'environment.json'
    if complete.exists() and not fresh:
        expected = read(complete)['pip_freeze_sha256']
        current = subprocess.check_output([str(python), '-B', '-m', 'pip', 'freeze'], env=env)
        if hashlib.sha256(current).hexdigest() != expected: raise ValueError('Environment changed since installation; no automatic destructive sync')
        if read(complete).get('pip_freeze_all_sha256'):
            current_all = subprocess.check_output([str(python), '-B', '-m', 'pip', 'freeze', '--all'], env=env)
            if hashlib.sha256(current_all).hexdigest() != read(complete)['pip_freeze_all_sha256']:
                raise ValueError('Environment bootstrap packages changed; no automatic overwrite')
        print('REUSE verified environment', flush=True); return
    run(['uv', 'pip', 'install', '--python', python, '--index-url', 'https://download.pytorch.org/whl/cu118', '--extra-index-url', 'https://pypi.org/simple',
         '--index-strategy', 'unsafe-best-match', 'torch==2.1.0+cu118', 'torchvision==0.16.0+cu118', 'torchaudio==2.1.0+cu118', 'numpy==1.26.4'], env=env)
    lock = MANIFESTS / 'requirements.lock.all.txt'
    if fresh and lock.exists():
        run(['uv', 'pip', 'install', '--python', python, '--extra-index-url', 'https://download.pytorch.org/whl/cu118',
             '--index-strategy', 'unsafe-best-match', '-r', lock], env=env)
    else:
        run(['uv', 'pip', 'install', '--python', python, '-r', ROOT / 'evaluation/h1/metrics/requirements-runtime.txt', MODELS / 'passt/source'], env=env)
    run([python, '-B', '-m', 'pip', 'check'], env=env)
    frozen = subprocess.check_output([str(python), '-B', '-m', 'pip', 'freeze'], env=env)
    (MANIFESTS / 'requirements.lock.txt').write_bytes(frozen)
    frozen_all = subprocess.check_output([str(python), '-B', '-m', 'pip', 'freeze', '--all'], env=env)
    (MANIFESTS / 'requirements.lock.all.txt').write_bytes(frozen_all)
    atomic(complete, {'python': str(python), 'base_python': PYTHON311, 'pip_freeze_sha256': hashlib.sha256(frozen).hexdigest(),
           'pip_freeze_all_sha256': hashlib.sha256(frozen_all).hexdigest(),
           'runtime_requirements_sha256': digest(ROOT / 'evaluation/h1/metrics/requirements-runtime.txt'), 'passthrough_source': PASST_COMMIT})


def verify():
    c = read(CONFIG)
    from evaluation.h1.metrics.pipeline import config, assets, environment
    missing, pinned = assets(config(CONFIG))
    result = {'missing_assets': missing, 'verified_asset_files': len(pinned), 'environment': environment(c)}
    atomic(MANIFESTS / 'verification.json', result)
    if missing: raise ValueError('Assets incomplete: ' + str(missing))
    print(json.dumps(result, ensure_ascii=False, indent=2))


def smoke_one(name, output):
    # Every invocation is one isolated process and only synthetic audio.
    import numpy as np
    from evaluation.h1.metrics.pipeline import config
    from evaluation.h1.metrics.adapters import create
    c = config(CONFIG); spec = c['models'][name]
    import torch
    torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
    if spec['device'] == 'cuda':
        if not torch.cuda.is_available(): raise ValueError('Configured GPU is unavailable')
        torch.cuda.reset_peak_memory_stats()
    seconds = {'vggish': 3, 'essentia_tags': 5, 'essentia_va': 5, 'clap_music': 2, 'passt': 3}[name]
    sr = spec['sample_rate']; t = np.arange(sr * seconds) / sr
    wave = (.08 * np.sin(2 * np.pi * 220 * t) + .03 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    start = time.monotonic(); model = create(name, spec, spec['device']); loaded = time.monotonic() - start
    texts = {'music_tags': 'calm, soft piano', 'music_caption': 'A calm instrumental piano piece.'} if name == 'clap_music' else {}
    start = time.monotonic(); results = model(wave, texts)
    if spec['device'] == 'cuda': torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    outputs = {}
    for key, value in results.items():
        a = np.asarray(value)
        outputs[key] = {'shape': list(a.shape), 'dtype': str(a.dtype), 'finite': bool(np.isfinite(a).all()), 'min': float(a.min()), 'max': float(a.max())}
        if not np.isfinite(a).all(): raise ValueError('Nonfinite real model output: ' + key)
    extra = {}
    if name in ('essentia_tags', 'essentia_va'):
        embedding = np.asarray(model.embed(wave)); extra['shared_embedding'] = {'shape': list(embedding.shape), 'dtype': str(embedding.dtype), 'finite': bool(np.isfinite(embedding).all())}
    record = {'status': 'passed', 'backend': name, 'load_status': 'passed', 'inference_status': 'passed', 'device': spec['device'],
              'synthetic_only': True, 'seconds': seconds, 'sample_rate': sr, 'batch_size': 1, 'load_seconds': loaded,
              'inference_seconds': elapsed, 'outputs': outputs, **extra,
              'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated() if spec['device'] == 'cuda' else None,
              'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved() if spec['device'] == 'cuda' else None}
    atomic(output, record); print(json.dumps(record, indent=2))


def smoke_models():
    verify()
    parent = MANIFESTS / 'smoke'
    folder = parent / (time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_' + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    for name, spec in read(CONFIG)['models'].items():
        env = cache_env(offline=True)
        if spec['device'] == 'cpu': env['CUDA_VISIBLE_DEVICES'] = ''
        output = folder / (name + '.json')
        with (folder / (name + '.log')).open('w') as log:
            try:
                run([ENV / 'bin/python', '-B', __file__, '--smoke-one', name, '--smoke-output', output], env=env, stdout=log, stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError:
                atomic(output, {'status': 'failed', 'backend': name, 'log': str(folder / (name + '.log'))})
                raise
        print('SMOKE PASSED', name, flush=True)
        run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader'], stdout=(folder / (name + '_gpu_after.txt')).open('w'))
    inventory_path = ROOT / 'evaluation/h1/metrics/metadata/asset_inventory.json'
    inventory = read(inventory_path)
    manifest = read(MANIFESTS / 'assets.json')
    for asset in manifest['models']:
        backend = asset['task'].split('/')[0]
        result = read(folder / (backend + '.json'))
        asset.update(load_status=result['load_status'], inference_status=result['inference_status'], smoke_result=str(folder / (backend + '.json')))
    inventory['installed_assets'] = manifest['models']
    atomic(inventory_path, inventory); atomic(MANIFESTS / 'assets.json', manifest)
    atomic(parent / 'latest.json', {'directory': str(folder), 'models': {name: str(folder / (name + '.json')) for name in read(CONFIG)['models']}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    for option in ('plan', 'install', 'verify', 'smoke-models', 'download-models', 'install-environment'): g.add_argument('--' + option, action='store_true')
    g.add_argument('--smoke-one', choices=('vggish', 'essentia_tags', 'essentia_va', 'clap_music', 'passt'))
    p.add_argument('--smoke-output', type=Path)
    a = p.parse_args()
    if a.smoke_one:
        if not a.smoke_output: p.error('--smoke-output required')
        smoke_one(a.smoke_one, a.smoke_output)
    elif a.smoke_models: smoke_models()
    elif a.verify: verify()
    elif a.install: install_models(); install_environment(); verify()
    elif a.download_models: install_models()
    elif a.install_environment: install_environment()
    else: print(json.dumps(plan(), ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
