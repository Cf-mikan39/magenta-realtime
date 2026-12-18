"""Separate H3 contracts: original H1 registration is read-only."""
import json
import subprocess
from pathlib import Path
from .common import *
from .augmentations.adapter import upstream, conditions, parameters


def contract(c):
    r = h1(c)
    directory = absolute(c['upstream'])
    commit = subprocess.check_output(['git', '-C', str(directory), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != c['upstream_commit']:
        raise ValueError('Pinned upstream commit differs')
    subprocess.run(['git', '-C', str(directory), 'diff', '--exit-code', 'HEAD', '--', 'code/aug.py', 'code/demo_aug.py', 'README.md'], check=True, capture_output=True)
    files = list((ROOT/'evaluation/h3').rglob('*.py')) + list((ROOT/'evaluation/h3/configs').glob('*.json'))
    files += [ROOT/'scripts/h3_stability_benchmark.py', ROOT/'scripts/run_h3_stability_benchmark.sh']
    files += [ROOT/'evaluation/h1/performance/tag_policy.py', ROOT/'evaluation/h1/performance/gemini_queue.py']
    pins = {str(p): digest(p) for p in files}
    pins.update({str(directory/p): digest(directory/p) for p in ['code/aug.py', 'code/demo_aug.py', 'README.md']})
    env = {'mrt2': versions()}
    # Capture actual projection interpreter's package versions, no NN import.
    proc = subprocess.run([python_path(r['config']['python']['projection']), '-B', str(ROOT/'scripts/h3_stability_benchmark.py'),
                           '--inspect-environment'], capture_output=True, text=True, timeout=60)
    if proc.returncode: raise RuntimeError('Projection environment inspection failed')
    env['projection'] = json.loads(proc.stdout)
    proc = subprocess.run([python_path(c['python_report']), '-B', str(ROOT/'scripts/h3_stability_benchmark.py'),
                           '--inspect-environment'], capture_output=True, text=True, timeout=60)
    if proc.returncode: raise RuntimeError('Report environment inspection failed')
    env['report'] = json.loads(proc.stdout)
    catalogue = []
    for name, severity in conditions(c, 'all', include_clean=False):
        params, _ = parameters(c, name, severity, 0, (512, 512))
        catalogue.append({'name': name, 'severity': severity, 'parameters': params})
    return seal({'config': c, 'h1_registration_sha': digest(absolute(c['h1_registration'])), 'h1_signature': r['signature'],
                 'sources': pins, 'environments': env, 'font_sha': digest(c['font']), 'catalogue': catalogue,
                 'scope': 'Static image-to-style robustness; no MRT2 music, no H4 concurrency',
                 'h1_model_config': r['models'], 'h1_vlm_settings': r['config']['vlm'],
                 'seed_rule': 'SHA256([global_seed,image_id,augmentation,severity]) prefix16 mod2**32',
                 'gemini_pilot': 'Not executed by assistant per user instruction; SDK/pacing tested with mocks'})


def validate_contract(p):
    if p['fingerprint'] != identity({k: v for k, v in p.items() if k != 'fingerprint'}):
        raise ValueError('H3 contract fingerprint differs')
    for path, sha in p['sources'].items():
        if digest(path) != sha: raise ValueError('H3 source changed: '+path)
    if digest(absolute(p['config']['h1_registration'])) != p['h1_registration_sha'] or digest(p['config']['font']) != p['font_sha']:
        raise ValueError('H1 parent or font changed')
    h1(p['config'])


def freeze(c):
    root = absolute(c['output'])
    p = contract(c)
    pilot = checked(root/'pilot/complete.json')
    if pilot['contract_fingerprint'] != p['fingerprint'] or not set(['V2','V3','D1','D2','D3','D4']).issubset(pilot['methods']):
        raise ValueError('Matching complete local-six Validation Pilot required before freeze')
    from .pipeline import verify_run
    verify_run(root/'pilot')
    publish(root/'freeze.json', {'contract': p, 'pilot_completion_sha': digest(root/'pilot/complete.json'),
            'gemini_real_pilot': 'unverified (user explicitly excluded API calls)',
            'test_score_tuning': False, 'test_execution_authorization': 'Separate --execute --allow-test and Gemini flags required'})
    return checked(root/'freeze.json')
