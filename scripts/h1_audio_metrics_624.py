#!/usr/bin/env python3
"""Explicit, recorded cohort amendment; original H1 extraction contract stays frozen."""
import argparse
import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.h1.common import absolute, atomic, digest, identity, read, METHODS, python_path

BASE = ROOT / 'outputs/evaluation/h1_audio_metrics_02'
RUN = ROOT / 'outputs/evaluation/h1_audio_metrics_624_01/main'
AUDIT = ROOT / 'outputs/evaluation/h1_short_audio_audit_20261209_01/audit.json'
EXCLUDED = '76205ff9-ebe3-4e9c-a644-e70878946ac9__e535618b-2b6a-4c9e-a107-75e1a569960d'


def filter_input(inputs, excluded, expected_count):
    """Remove a whole image, never just a reference or one method's output."""
    refs, generated = inputs['references'], inputs['generated']
    ids = [r['image_id'] for r in refs]
    if len(ids) != expected_count or len(set(ids)) != expected_count or excluded not in ids:
        raise ValueError('Unexpected reference cohort')
    if set(inputs['methods']) != set(METHODS):
        raise ValueError('All seven methods required')
    for method in METHODS:
        rows = [r for r in generated if r['method'] == method]
        if len(rows) != expected_count or {r['image_id'] for r in rows} != set(ids):
            raise ValueError('Methods must have exactly the same complete cohort')
    if len(generated) != expected_count * len(METHODS):
        raise ValueError('Unexpected generated records')
    result = copy.deepcopy(inputs)
    for key in ('references', 'generated'):
        result[key] = [r for r in result[key] if r['image_id'] != excluded]
    result['meaning'] = 'User-approved short-reference exclusion, applied to Reference and all seven methods; parent cohort retained separately'
    return result


def pinned_files():
    return [BASE / 'freeze.json', BASE / 'main/plan.json', AUDIT,
            Path(__file__).resolve(), ROOT / 'scripts/run_h1_audio_metrics_624.sh']


def prepare():
    import soundfile as sf
    parent, frozen, audit = read(BASE / 'main/plan.json'), read(BASE / 'freeze.json'), read(AUDIT)
    if parent['mode'] != 'main' or parent['contract'] != frozen:
        raise ValueError('Original failed plan must use the unchanged Main freeze')
    if frozen['sha256'] != identity({k: v for k, v in frozen.items() if k != 'sha256'}):
        raise ValueError('Original contract fingerprint mismatch')
    if audit['freeze_sha256'] != digest(BASE / 'freeze.json'):
        raise ValueError('Audit/freeze mismatch')
    if len(audit['short']) != 1 or audit['short'][0]['image_id'] != EXCLUDED:
        raise ValueError('Only the explicitly approved short-reference image may be excluded')
    inputs = filter_input(parent['input'], EXCLUDED, 625)
    # Headers only; no Test scores or learned features influence this exclusion.
    for row in parent['input']['references'] + parent['input']['generated']:
        info = sf.info(row['path'])
        policy = frozen['config']['preprocessing']
        short = info.frames < round(policy['start_seconds'] * info.samplerate) + round(policy['seconds'] * info.samplerate)
        if short != (row['image_id'] == EXCLUDED and row['method'] == 'Reference'):
            raise ValueError('Audio eligibility differs from approved header audit')
    amendment = {
        'schema': 'h1_common624_short_reference_v1',
        'authorization': '2026-12-09 user: 1件を7方式共通で評価から除外する（推奨）',
        'timing': 'After Main generation and first VGGish failure; based on header duration, not evaluation scores',
        'reason': 'Reference is 17.749115646258502 seconds; frozen first-20s/no-padding policy cannot process it',
        'excluded_image_id': EXCLUDED, 'excluded_reference': audit['short'][0],
        'parent_evaluation_contract_sha': frozen['sha256'],
        'parent_counts': {'references': 625, 'generated': 4375},
        'effective_counts': {'references': 624, 'generated': 4368, 'total': 4992},
        'feature_contract_unchanged': True,
        'preservation': 'Original freeze, generation registration, failed evaluation and all WAVs retained unchanged',
        'pins': {str(p): digest(p) for p in pinned_files()},
    }
    amendment['sha256'] = identity(amendment)
    plan = dict(parent, input=inputs, input_amendment={
        'path': str(RUN / 'amendment.json'), 'sha256': amendment['sha256']})
    if RUN.exists():
        if read(RUN / 'amendment.json') != amendment or read(RUN / 'plan.json') != plan:
            raise ValueError('Existing amended run differs; never overwrite it')
        return
    RUN.mkdir(parents=True, exist_ok=False)
    atomic(RUN / 'amendment.json', amendment)
    atomic(RUN / 'plan.json', plan)
    print('Prepared: Reference624 + Generated4368; no inference started', flush=True)


def verify():
    amendment = read(RUN / 'amendment.json')
    if amendment['sha256'] != identity({k: v for k, v in amendment.items() if k != 'sha256'}):
        raise ValueError('Amendment fingerprint mismatch')
    if set(amendment['pins']) != {str(p) for p in pinned_files()}:
        raise ValueError('Amendment pins incomplete')
    for path, sha in amendment['pins'].items():
        if digest(path) != sha:
            raise ValueError('Pinned amendment input/source changed: ' + path)
    parent = read(BASE / 'main/plan.json')
    if parent['contract'] != read(BASE / 'freeze.json'):
        raise ValueError('Parent freeze changed')
    expected = dict(parent, input=filter_input(parent['input'], EXCLUDED, 625),
                    input_amendment={'path': str(RUN / 'amendment.json'), 'sha256': amendment['sha256']})
    if read(RUN / 'plan.json') != expected or amendment['excluded_image_id'] != EXCLUDED:
        raise ValueError('Amended cohort/plan changed')
    return expected


def evaluate():
    from evaluation.h1.metrics import pipeline as p
    plan = verify()
    reg = plan['contract']
    print('[H1-624] Verifying original sources, assets, environment and complete 625-image generation. This can take several minutes.', flush=True)
    p.verify_contract(reg)
    current = p.config()
    env = p.environment(current)
    if current != reg['config'] or env != reg['environment'] or p.sources() != reg['sources']:
        raise ValueError('Original evaluation config/environment/source set differs from freeze')
    if digest(absolute(current['dataset_audit'])) != reg['dataset_audit_sha']:
        raise ValueError('Original dataset audit changed')
    # Unmodified adapter checks original generation registration and ALL 4375 WAVs.
    original = p.source_manifest(current, 'main', include_annotations=True)
    if original != read(BASE / 'main/plan.json')['input']:
        raise ValueError('Original complete generation/input differs from failed plan')
    verify()
    if (RUN / 'complete.json').exists():
        completion = read(RUN / 'complete.json')
        p.verify_complete(RUN, completion)
        print('[H1-624] Already complete; all sealed files verified.', flush=True)
        return
    logs = RUN / 'logs'
    logs.mkdir(exist_ok=True)
    for name, spec in current['models'].items():
        if not spec['enabled']:
            continue
        verify()
        print('[H1-624] ' + name + ' started (valid feature caches reused); log: ' + str(logs / (name + '.log')), flush=True)
        worker_env = {**os.environ, **current.get('runtime_environment', {}),
                      'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}
        if spec['device'] == 'cpu':
            worker_env['CUDA_VISIBLE_DEVICES'] = ''
        with (logs / (name + '.log')).open('a') as log:
            result = subprocess.run([python_path(current['python']), '-B', str(ROOT / 'scripts/h1_audio_metrics.py'),
                                     '--worker', name, '--run-root', str(RUN), '--explicit-evaluation'],
                                    env=worker_env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('Backend failed: ' + name + '; see ' + str(logs / (name + '.log')))
        print('[H1-624] ' + name + ' complete', flush=True)
    verify()
    print('[H1-624] Aggregating unchanged metrics for the common 624-image cohort.', flush=True)
    from evaluation.h1.metrics.reports import aggregate
    # Separate report; never publish this as the original 625-image evaluation.
    # Supplying the identical aggregation config suppresses legacy publication
    # to the original 625-image report without changing any metric settings.
    out = aggregate(RUN, aggregation_config=current)
    report = out / 'report.md'
    disclosure = ('User-approved cohort amendment: 624 images, seven methods (4368 generated). '
                  'One 17.749s reference and its seven generated counterparts excluded before completed scoring. '
                  'Original 625-image generation retained. See ../../amendment.json.\n\n')
    report.write_text(disclosure + report.read_text(), encoding='utf-8')
    atomic(RUN / 'evaluation_summary.json', {'status': 'complete', 'counts': {'references': 624, 'generated': 4368},
           'input_amendment': plan['input_amendment'], 'aggregate': str(out), 'feature_contract_sha': reg['sha256']})
    verify()
    complete = {'status': 'complete', 'mode': 'main', 'contract': reg, 'input_amendment': plan['input_amendment'],
                'files': {str(f.relative_to(RUN)): digest(f) for f in RUN.rglob('*')
                          if f.is_file() and 'logs' not in f.relative_to(RUN).parts and f.name != 'complete.json'}}
    atomic(RUN / 'complete.json', complete)
    print('[H1-624] Complete: ' + str(RUN), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prepare', action='store_true', help='Seal cohort amendment; no inference')
    group.add_argument('--evaluate', action='store_true', help='Explicitly run acoustic evaluation')
    args = parser.parse_args()
    RUN.parent.mkdir(parents=True, exist_ok=True)
    with (RUN.parent / '.execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            prepare()
        elif args.evaluate:
            evaluate()
        else:
            verify()
            print('Prepared cohort verified; use --evaluate to start.')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(type(error).__name__ + ': ' + str(error), file=sys.stderr)
        raise SystemExit(1)
