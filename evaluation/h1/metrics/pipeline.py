"""Offline feature extraction jobs, preregistration and immutable feature caches."""
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import fcntl
import numpy as np
from evaluation.h1.common import ROOT, absolute, python_path, read, atomic, digest, identity
from .inputs import source_manifest

DEFAULT = ROOT / 'evaluation/h1/metrics/configs/audio_metrics.json'


def config(path=DEFAULT):
    c = read(absolute(path))
    for key in ('preprocessing', 'genre_mapping', 'instrument_mapping', 'emotion_mapping'):
        c[key] = read(absolute(c[key + '_file']))
    from .tags import validate
    c['tag_taxonomies'] = validate(c)
    if c['protocol']['test_used_for_tuning']:
        raise ValueError('Test must not be used for protocol selection')
    if c['preprocessing']['seconds'] != 20 or c['preprocessing']['start_seconds'] != 0:
        raise ValueError('This registered H1 protocol uses the first 20s; new interval needs a separately reviewed protocol')
    if c['preprocessing']['loudness_normalization'] or c['preprocessing']['policy'] != 'fixed_gain':
        raise ValueError('Use the predeclared fixed global gain')
    if c['clap_text_fields'] != ['music_tags', 'music_caption']:
        raise ValueError('All methods must share MUSE reference tags/caption')
    if not all(c['models'][name]['enabled'] for name in ('vggish', 'essentia_tags', 'essentia_va', 'clap_music')):
        raise ValueError('Primary FAD/Genre/Instrument/VA/CLAP models must remain enabled; missing assets are explicit blockers')
    for key in ('output', 'cache'):
        if not absolute(c[key]).is_relative_to(ROOT / 'outputs/evaluation'):
            raise ValueError('Use new outputs/evaluation directories')
    return c


def sources():
    files = list((ROOT / 'evaluation/h1/metrics').rglob('*.py'))
    files += list((ROOT / 'evaluation/h1/metrics/metadata').glob('*.json'))
    files += [ROOT / 'evaluation/h1/common.py', ROOT / 'projection/direct_text_data.py', ROOT / 'scripts/h1_audio_metrics.py', ROOT / 'scripts/run_h1_audio_metrics.sh']
    files += [ROOT / 'evaluation/h1/tag_review/statistics.py', ROOT / 'evaluation/h1/tag_review/data.py']
    return {str(p): digest(p) for p in files if p.is_file()}


def packages():
    names = ['numpy', 'scipy', 'soundfile', 'matplotlib', 'torch', 'essentia-tensorflow', 'laion-clap', 'transformers', 'hear21passt', 'fadtk', 'resampy']
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    distributions = {d.metadata['Name']: d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    return {'python': sys.version, 'executable': sys.executable, 'packages': versions,
            'all_distribution_versions': dict(sorted(distributions.items()))}


def assets(c):
    missing, pinned = [], {}
    def pin(path, expected, label):
        p = absolute(path)
        if not p.is_file() or not expected:
            missing.append(label + ': missing file or reviewed SHA')
        elif digest(p) != expected:
            raise ValueError('Evaluation asset SHA mismatch: ' + str(p))
        else:
            pinned[str(p)] = expected
    for name, spec in c['models'].items():
        if not spec['enabled']:
            continue
        for label, value in spec['assets'].items():
            pin(value['path'], value.get('sha256'), name + '/' + label)
        for directory, checks in [('source_directory', 'source_sha256_files'), ('tokenizer_directory', 'tokenizer_sha256_files')]:
            if directory in spec:
                if not spec.get(checks):
                    missing.append(name + ': local source/tokenizer file SHA list missing')
                for file, sha in spec.get(checks, {}).items():
                    p = absolute(spec[directory]) / file
                    if not p.resolve().is_relative_to(absolute(spec[directory])):
                        raise ValueError('Asset path escapes local directory')
                    pin(p, sha, name + '/' + file)
        for auxiliary in spec.get('auxiliary_tokenizers', {}).values():
            for file, sha in auxiliary['sha256_files'].items():
                pin(absolute(auxiliary['directory']) / file, sha, name + '/import_tokenizer/' + file)
    return missing, pinned


def environment(c):
    executable = python_path(c['python'])
    if not Path(executable).is_file():
        return {'status': 'missing_environment', 'executable': executable}
    result = subprocess.run([executable, '-B', str(ROOT / 'scripts/h1_audio_metrics.py'), '--inspect-environment'],
                            capture_output=True, text=True, env={**os.environ, **c.get('runtime_environment', {}), 'CUDA_VISIBLE_DEVICES': ''}, timeout=60)
    if result.returncode:
        return {'status': 'invalid_environment', 'exit_code': result.returncode}
    return {'status': 'inspected', **json.loads(result.stdout)}


def contract(c, env, pinned):
    payload = {'config': c, 'sources': sources(), 'environment': env, 'assets': pinned,
               'dataset_audit_sha': digest(absolute(c['dataset_audit']))}
    return payload | {'sha256': identity(payload)}


def preflight(c):
    missing, pinned = assets(c)
    env = environment(c)
    dependencies = ['numpy', 'scipy', 'soundfile', 'matplotlib'] + [p for s in c['models'].values() if s['enabled'] for p in s['packages']]
    for name in sorted(set(dependencies)):
        if not env.get('packages', {}).get(name):
            missing.append('dependency: ' + name)
    pilot = source_manifest(c, 'pilot', include_annotations=False)
    seven = source_manifest(c, 'pilot_seven', include_annotations=False) if c.get('pilot_seven_run') else {'status': 'not_configured'}
    # Do not inspect Test contents or decode Test waveforms during preparation.
    main = source_manifest(c, 'main', include_annotations=False)
    return {'status': 'passed_with_pending' if missing or main['status'] != 'ready' else 'ready',
            'static_validation': 'passed', 'real_inference': 'not_run', 'missing_assets_or_dependencies': missing,
            'pilot_ready': not missing and pilot['status'] == 'ready',
            'main_input_ready': main['status'] == 'ready',
            'pilot': {k: v for k, v in pilot.items() if k not in ('references', 'generated')},
            'pilot_counts': {'reference': len(pilot['references']), 'generated': len(pilot['generated'])},
            'pilot_seven': {k: v for k, v in seven.items() if k not in ('references', 'generated')},
            'pilot_seven_counts': {'reference': len(seven.get('references', [])), 'generated': len(seven.get('generated', []))},
            'main': {k: v for k, v in main.items() if k not in ('references', 'generated')},
            'contract': contract(c, env, pinned), 'freeze_exists': (absolute(c['output']) / 'freeze.json').exists(),
            'protocol_review': c['protocol'], 'test_audio_analysis': 'not performed'}


def verify_contract(registration):
    if registration['sha256'] != identity({k: v for k, v in registration.items() if k != 'sha256'}):
        raise ValueError('Evaluation contract fingerprint mismatch')
    for path, sha in (registration['sources'] | registration['assets']).items():
        if digest(path) != sha:
            raise ValueError('Frozen evaluation source/asset changed: ' + path)


def freeze(c):
    root = absolute(c['output'])
    if (root / 'main').exists():
        raise ValueError('Cannot select/freeze protocol after Main evaluation starts')
    p = preflight(c)
    if p['missing_assets_or_dependencies'] or not all(c['protocol'][k] for k in ('pilot_reviewed', 'mapping_reviewed', 'window_and_gain_reviewed')):
        raise ValueError('Review protocol and complete local model/environment setup before freeze')
    pilot_mode = 'pilot_seven' if c.get('pilot_seven_run') else 'pilot'
    pilot = read(root / pilot_mode / 'complete.json')
    if c.get('pilot_seven_run') and (pilot.get('mode') != 'pilot_seven' or p['pilot_seven']['status'] != 'ready'):
        raise ValueError('Complete common seven-method Validation Pilot required')
    # Review flags may change after Pilot; computational settings must not.
    prior, current = dict(pilot['contract']['config']), dict(c)
    prior.pop('protocol'); current.pop('protocol')
    if prior != current or pilot['status'] != 'complete':
        raise ValueError('Matching completed Validation Pilot required')
    if pilot['contract']['sources'] != p['contract']['sources'] or pilot['contract']['assets'] != p['contract']['assets'] or pilot['contract']['environment'] != p['contract']['environment']:
        raise ValueError('Pilot source/model/environment changed')
    verify_complete(root / pilot_mode, pilot)
    file = root / 'freeze.json'
    if file.exists():
        if read(file) != p['contract']:
            raise ValueError('Different frozen evaluation protocol; use a fresh output')
    else:
        atomic(file, p['contract'])
    return p['contract']


def cached(cache, key, producer):
    cache.mkdir(parents=True, exist_ok=True)
    meta, arrays = cache / (key + '.json'), cache / (key + '.npz')
    with (cache / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if meta.exists():
            value = read(meta)
            if value['key'] != key or value['sha256'] != digest(arrays) or value['fingerprint'] != identity({k: v for k, v in value.items() if k != 'fingerprint'}):
                raise ValueError('Feature cache corrupt; do not silently reuse/recompute')
            return value
        features, diagnostic = producer()
        for a in features.values():
            from .numerics import finite
            finite(a)
        with tempfile.NamedTemporaryFile(dir=cache, suffix='.npz', delete=False) as f:
            np.savez_compressed(f, **features)
            temp = f.name
        os.replace(temp, arrays)
        value = {'status': 'complete', 'key': key, 'arrays': str(arrays), 'sha256': digest(arrays), 'diagnostic': diagnostic}
        value['fingerprint'] = identity(value)
        atomic(meta, value)
        return value


def worker(run, name, factory=None):
    plan = read(run / 'plan.json')
    reg, c = plan['contract'], plan['contract']['config']
    verify_contract(reg)
    if digest(absolute(c['dataset_audit'])) != reg['dataset_audit_sha']:
        raise ValueError('Registered dataset audit changed')
    if plan['mode'] == 'main' and factory is None:
        if read(absolute(c['output']) / 'freeze.json') != reg:
            raise ValueError('Main worker requires frozen evaluation protocol')
    if factory is None and packages() != {k: v for k, v in reg['environment'].items() if k != 'status'}:
        raise ValueError('Worker environment differs from preregistered evaluation environment')
    spec = c['models'][name]
    # Lazy: even an empty/cache-complete job must not load a neural model.
    model = None
    completed = []
    for row in plan['input']['references'] + plan['input']['generated']:
        if digest(row['path']) != row['audio_sha']:
            raise ValueError('Source WAV changed, including on a feature-cache hit')
        texts = {key: row['annotation'][key] for key in c['clap_text_fields']} if name == 'clap_music' else {}
        key = identity({'audio_sha': row['audio_sha'], 'model': spec, 'texts': texts,
                        'preprocessing': c['preprocessing'], 'implementation': reg['sources'],
                        'environment': reg['environment']})
        def produce():
            nonlocal model
            from .audio import prepare
            wave, diagnostic = prepare(row['path'], row['audio_sha'], c['preprocessing'], spec['sample_rate'])
            if model is None:
                if factory is None:
                    from .adapters import create
                    model = create(name, spec, spec['device'])
                else:
                    model = factory(name, spec, spec['device'])
            return model(wave, texts), diagnostic
        value = cached(absolute(c['cache']) / name, key, produce)
        completed.append(row | {'evaluation_config_sha': reg['sha256'], 'backend': name,
                                'feature_cache': value, 'status': 'complete'})
    atomic(run / 'features' / (name + '.json'), {'status': 'complete', 'contract_sha': reg['sha256'], 'records': completed})


def verify_complete(root, completion):
    for name, sha in completion['files'].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root.resolve()) or digest(p) != sha:
            raise ValueError('Completed evaluation artifact changed')


def evaluate(c, mode):
    p = preflight(c)
    if p['missing_assets_or_dependencies']:
        raise ValueError('Local evaluation models/environment missing; see --preflight')
    reg = p['contract']
    root = absolute(c['output'])
    if mode == 'main':
        frozen = read(root / 'freeze.json')
        verify_contract(frozen)
        if frozen != reg:
            raise ValueError('Freeze config/model/environment mismatch')
        if p['main']['status'] != 'ready':
            raise ValueError('Complete AGENTS20 Main required; no generation will be started')
    run = root / mode
    if (run / 'complete.json').exists():
        complete = read(run / 'complete.json')
        verify_complete(run, complete)
        if complete['contract'] != reg:
            raise ValueError('Existing evaluation uses different config')
        return complete
    manifest = source_manifest(c, mode, include_annotations=True)
    if manifest.get('status') != 'ready':
        raise ValueError('Completed registered input required; see --preflight')
    plan = {'mode': mode, 'contract': reg, 'input': manifest, 'real_evaluation': True}
    if (run / 'plan.json').exists() and read(run / 'plan.json') != plan:
        raise ValueError('Partial evaluation protocol changed; use new output')
    run.mkdir(parents=True, exist_ok=True)
    atomic(run / 'plan.json', plan)
    (run / 'logs').mkdir(exist_ok=True)
    # Each backend runs in its own process. No coexistence with MRT2/JAX.
    for name, spec in c['models'].items():
        if not spec['enabled']:
            continue
        verify_contract(reg)
        env = {**os.environ, **c.get('runtime_environment', {}), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}
        if spec['device'] == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        with (run / 'logs' / (name + '.log')).open('a') as log:
            r = subprocess.run([python_path(c['python']), '-B', str(ROOT / 'scripts/h1_audio_metrics.py'),
                                '--worker', name, '--run-root', str(run), '--explicit-evaluation'], env=env, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            raise RuntimeError('Evaluation backend failed; generation remains intact: ' + name)
    from .reports import aggregate
    aggregate(run)
    complete = {'status': 'complete', 'mode': mode, 'contract': reg, 'files': {str(f.relative_to(run)): digest(f) for f in run.rglob('*') if f.is_file() and 'logs' not in f.relative_to(run).parts}}
    atomic(run / 'complete.json', complete)
    return complete
