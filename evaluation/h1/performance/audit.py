"""Read-only registration/Validation readiness audit, no raw Test access."""
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request
from evaluation.h1.common import ROOT, read, digest, identity, absolute, verify_files, python_path


def environment(reg):
    checks = {}
    snippet = 'import json,sys,importlib.metadata as m; print(json.dumps({"python":sys.version,"executable":sys.executable,"packages":{p:m.version(p) for p in sys.argv[1:]}}))'
    for role, prior in reg['environments'].items():
        result = subprocess.run([python_path(reg['config']['python'][role]), '-B', '-c', snippet, *prior['packages']],
                                capture_output=True, text=True, timeout=30)
        if result.returncode:
            checks[role] = {'status': 'unavailable'}
        else:
            current = json.loads(result.stdout)
            checks[role] = {'status': 'matched' if all(current[k] == prior[k] for k in current) else 'changed', 'current': current}
    return checks


def audit(generation_config, evaluation_config, check_environment=True, check_ollama=True):
    from evaluation.h1.pipeline import config_parts
    from evaluation.h1.metrics.pipeline import config, verify_complete, verify_contract
    c = config_parts(absolute(generation_config))
    ec = config(evaluation_config)
    root = absolute(c['output'])
    reg = read(root / 'registration.json')
    from .tag_policy import verify_amendments
    amendments = verify_amendments(reg)
    from .local_vlm import verify_policy
    local_policy = verify_policy(reg)
    if reg['signature'] != identity({k:v for k,v in reg.items() if k != 'signature'}) or reg['config'] != c:
        raise ValueError('Generation registration/config mismatch')
    if (read(root/'main_images.json') != reg['dataset']['sets']['main'] or
        read(root/'pilot_images.json') != reg['dataset']['sets']['pilot'] or
        (root/'vlm_prompt.txt').read_text() != c['vlm']['prompt']):
        raise ValueError('Registered image lists/prompt changed')
    pilot = root / 'pilot'
    gp = read(pilot / 'plan.json')
    gs = read(pilot / 'summary.json')
    if gp['mode'] != 'pilot' or gs['status'] != 'complete' or gs['registration'] != reg['signature'] or gp['selected'] != reg['dataset']['sets']['pilot']:
        raise ValueError('Matching completed Validation Pilot required')
    if any(r['split'] != 'val' for r in gp['selected']):
        raise ValueError('No Test inspection during preparation')
    verify_files(pilot, gs['files'])
    eroot = absolute(ec['output'])
    ep = eroot / 'pilot_seven'
    ev = read(ep / 'complete.json')
    verify_complete(ep, ev)
    if ev['status'] != 'complete' or ev['mode'] != 'pilot_seven':
        raise ValueError('Complete common seven-method evaluation required')
    computational = lambda v: {k:x for k,x in v.items() if k != 'protocol'}
    if computational(ev['contract']['config']) != computational(ec):
        raise ValueError('Evaluation computational config changed after Pilot')
    if ev['contract']['dataset_audit_sha'] != digest(absolute(ec['dataset_audit'])):
        raise ValueError('Static dataset audit changed')
    protected = {**reg['sources'], **ev['contract']['sources'], **ev['contract']['assets']}
    for path, sha in protected.items():
        if digest(path) != sha:
            raise ValueError('Registered source/model SHA changed: ' + path)
    frozen = eroot / 'freeze.json'
    if frozen.exists():
        f = read(frozen); verify_contract(f)
        if f['config'] != ec:
            raise ValueError('Frozen evaluation config differs from current')
    env = environment(reg) if check_environment else {'status': 'not_checked'}
    if check_environment and any(v['status'] != 'matched' for v in env.values()):
        raise ValueError('Registered generation environment changed')
    pending = []
    if not frozen.exists():
        pending.append('AGENTS21 evaluation Freeze has not been executed')
    if not ec['protocol']['pilot_reviewed']:
        pending.append('protocol.pilot_reviewed is still false; user updates it after review')
    gemini = {'api_key_present_in_this_process': bool(os.environ.get('GEMINI_API_KEY')),
              'usage_acknowledged_in_this_process': c['vlm']['external_api_approved'] or os.environ.get('H1_ALLOW_GEMINI') == '1'}
    if not all(gemini.values()):
        pending.append('Gemini key/usage acknowledgement not present in this process; set in execution shell, values are never recorded')
    ollama = {'status': 'not_checked'}
    if check_ollama:
        from evaluation.h1.conditions import ollama_server_digests
        try:
            with urllib.request.urlopen(c['vlm']['ollama_host'] + '/api/tags', timeout=3) as response:
                tags = json.load(response)['models']
            checks = {}
            for method in ('V2', 'V3'):
                model = c['models']['methods'][method]
                expected = ollama_server_digests(model, c['models']['ollama_root'])
                found = [v for v in tags if v.get('name') == model['model']]
                checks[method] = {'model': model['model'], 'matched': len(found) == 1 and found[0].get('digest','').removeprefix('sha256:') in expected}
            ollama = {'status': 'matched' if all(v['matched'] for v in checks.values()) else 'mismatch', 'models': checks}
        except Exception as exc:
            reason = getattr(exc, 'reason', None)
            ollama = {'status': 'unavailable', 'exception_type': type(exc).__name__,
                      'reason_type': type(reason).__name__ if reason else None, 'errno': getattr(reason, 'errno', None)}
        if ollama['status'] != 'matched':
            pending.append('Ollama two-model identity/availability needs verification')
    free = shutil.disk_usage(root).free
    # Estimate only deterministic WAV payload sizes, not compute performance.
    wav_bytes = 625 * 7 * (20 * 48000 * 2 * 4)
    estimate = {'free_bytes': free, 'main_original_float_wav_payload_bytes': wav_bytes,
                'main_original_plus_listening_payload_bytes': 2 * wav_bytes,
                'note': 'Excludes features, JSON, logs, filesystem overhead; figure is storage planning, not a measured runtime'}
    if free < 2 * wav_bytes:
        pending.append('Free space below original+listening WAV payload estimate')
    if (root / 'main').exists():
        pending.append('Main output already exists: original runner will preserve partial output; do not overwrite/resume by changing registration')
    return {'status': 'passed_with_pending' if pending else 'ready', 'decision': 'A',
            'input_amendments': amendments,
            'local_vlm_input_policy': local_policy,
            'input_policy_status': 'post-registration amendment explicitly recorded' if amendments else 'original registered input policy',
            'generation_registration': reg['signature'], 'generation_registration_valid': True,
            'generation_sources': reg['sources'], 'evaluation_sources': ev['contract']['sources'],
            'generation_pilot_complete': True, 'evaluation_pilot_complete': True,
            'evaluation_freeze_exists': frozen.exists(), 'evaluation_protocol': ec['protocol'],
            'environment': env, 'gemini': gemini, 'ollama': ollama, 'storage': estimate,
            'pending': pending, 'test_raw_metadata_or_media_access': False,
            'new_registration_or_freeze': False, 'inference': 'not_run'}
