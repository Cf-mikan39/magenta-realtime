#!/usr/bin/env python3
"""Read-only AGENTS24 conservation checks on saved Validation artifacts."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.h1.common import read, digest, atomic, absolute


def compare(a, b, path='', differences=None):
    differences = [] if differences is None else differences
    if isinstance(a, dict):
        for k, v in a.items():
            compare(v, b[k], path + '/' + k, differences)
    elif isinstance(a, list):
        if len(a) != len(b): raise ValueError('Length changed: ' + path)
        for i, (x, y) in enumerate(zip(a, b)): compare(x, y, path + '/' + str(i), differences)
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        if not np.isclose(a, b, rtol=0, atol=1e-7): raise ValueError('Core numerical result changed: ' + path)
        differences.append(abs(float(a) - float(b)))
    elif a != b:
        raise ValueError('Core result changed: ' + path)
    return differences


def verify(snapshot, old, new):
    before = read(snapshot)
    protected = {p: sha for p, sha in before['files'].items() if p.startswith('outputs/') or '/tag_review/' in p}
    protected |= before['pilot_feature_arrays']
    for p, sha in protected.items():
        if digest(absolute(p)) != sha: raise ValueError('Protected artifact changed: ' + p)
    a, b = read(old / 'metrics.json'), read(new / 'metrics.json')
    delta = compare(a['fad'], b['fad'])
    delta += compare(a['va_correlations'], b['va_correlations'])
    delta += compare(a['clap_retrieval'], b['clap_retrieval'])
    prefixes = ('target_va_', 'reference_va_', 'clap_', 'passt_', 'valence', 'arousal', 'target_valence', 'target_arousal')
    count = 0
    for key in a['statistics']:
        if key.startswith(prefixes):
            delta += compare(a['statistics'][key], b['statistics'][key]); count += 1
    by = {r['sample_id']: r for r in b['per_sample']}
    for row in a['per_sample']:
        for k, v in row.items():
            if k.startswith(prefixes): delta += compare(v, by[row['sample_id']][k])
    plan = read(old.parents[1] / 'plan.json')
    waves = {r['path']: r['audio_sha'] for r in plan['input']['references'] + plan['input']['generated']}
    for p, sha in waves.items():
        if digest(p) != sha: raise ValueError('Original WAV changed: ' + p)
    from evaluation.h1.metrics.pipeline import config
    c = config()
    mappings = {}
    for kind, path in c['tag_taxonomy_files'].items():
        candidate = absolute('outputs/evaluation/h1_tag_metrics_review_01/label_mapping/' + kind + '_candidate.json')
        if digest(absolute(path)) != digest(candidate): raise ValueError('AGENTS23 taxonomy changed')
        mappings[kind] = digest(candidate)
    return {'status': 'passed', 'new_analysis': str(new), 'old_analysis': str(old),
            'protected_files_checked': len(protected), 'npz_checked': len(before['pilot_feature_arrays']),
            'source_wavs_checked': len(waves), 'core_statistics_checked': count,
            'core_numeric_fields_checked': len(delta), 'maximum_absolute_difference': max(delta), 'atol': 1e-7, 'rtol': 0,
            'taxonomy_sha': mappings, 'before_config_sha': before['formal_config_sha'],
            'after_config_sha': digest(absolute('evaluation/h1/metrics/configs/audio_metrics.json')),
            'candidate_config_sha': before['candidate_config_sha'], 'new_inference': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, required=True); p.add_argument('--old', type=Path, required=True)
    p.add_argument('--new', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    result = verify(a.snapshot.resolve(), a.old.resolve(), a.new.resolve())
    atomic(a.output, result); print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
