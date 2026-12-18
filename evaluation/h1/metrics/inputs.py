"""Read-only adapters for AGENTS20 Main and saved AGENTS18/19 Val Pilot."""
import ast
from pathlib import Path
from evaluation.h1.common import read, digest, absolute, verify_files, METHODS


def annotation(row):
    def tags(key):
        v = row.get(key, [])
        if isinstance(v, str):
            v = ast.literal_eval(v)
        if not isinstance(v, list) or not all(isinstance(s, str) for s in v):
            raise ValueError('Invalid instrument annotation')
        return v
    return {k: row.get(k) for k in ('genre', 'emotion', 'valence', 'arousal', 'music_tags', 'music_caption')} | {
        'lead_instruments': tags('lead_instruments'), 'supporting_instruments': tags('supporting_instruments')}


def source_manifest(config, mode, include_annotations=False):
    audit = read(absolute(config['dataset_audit']))
    selected = audit['sets']['main' if mode == 'main' else 'pilot']
    common = mode == 'pilot_seven' or mode == 'main' and config.get('generation_config_file')
    provenance, clips = {}, None
    if common:
        from .common_input import manifests
        provenance, clips = manifests(config, mode, selected)
        if provenance['status'] != 'ready':
            return provenance
        specifications = [(None, method, None) for method in METHODS]
    elif mode == 'main':
        root = absolute(config['main_run'])
        if not (root / 'summary.json').is_file():
            return {'status': 'pending_input', 'reason': 'AGENTS20 Main not generated', 'expected_reference': 625, 'expected_generated': 4375}
        complete, plan = read(root / 'summary.json'), read(root / 'plan.json')
        if complete['status'] != 'complete' or plan['mode'] != 'main' or complete['registration'] != plan['signature']:
            raise ValueError('Incomplete/wrong AGENTS20 Main')
        verify_files(root, complete['files'])
        if len(selected) != 625 or plan['selected'] != selected or set(plan['methods']) != set(METHODS):
            raise ValueError('Main must use the registered identical Test625 x seven methods')
        specifications = [(root, method, None) for method in METHODS]
    else:
        specifications = [(absolute(s['root']), s['method'], s['legacy_method']) for s in config['pilot_sources']]
    references, generated = [], []
    for row in selected:
        if row['split'] != ('test' if mode == 'main' else 'val'):
            raise ValueError('Split separation violated')
        base = {'image_id': row['id'], 'annotation_group_id': row['group_id'], 'dataset': 'MUSE-VA', 'split': row['split'],
                'reference_audio_sha': row['audio_sha256']}
        if include_annotations:
            base['annotation'] = annotation(row)
        references.append(base | {'sample_id': row['id'] + '__reference', 'method': 'Reference', 'generation_seed': None,
                                  'path': row['audio_path'], 'audio_sha': row['audio_sha256']})
        for root, method, legacy in specifications:
            if common:
                root, path, clip = clips[row['id'], method]
                candidates = [path]
            elif legacy:
                folder = root / 'audio' / legacy
                if not folder.is_dir():
                    folder = root / 'audio'
                candidates = list(folder.glob(row['id'] + '_' + legacy + '_seed0.json'))
            else:
                candidates = list((root / 'audio').glob(row['id'] + '_' + method + '_seed0.json'))
            if len(candidates) != 1:
                raise ValueError('Missing/ambiguous completed audio manifest: ' + method + ' ' + row['id'])
            clip = read(candidates[0])
            if clip['status'] != 'complete' or clip['image_id'] != row['id']:
                raise ValueError('Clip incomplete or ID mismatch')
            wave = (root / clip['wav']).resolve()
            sha = clip.get('wav_sha256')
            if sha is None:
                sha = clip['files'][clip['wav']]
            if digest(wave) != sha:
                raise ValueError('Generated WAV SHA mismatch')
            generated.append(base | provenance | {'sample_id': row['id'] + '__' + method + '__seed0', 'method': method,
                                     'generation_seed': 0, 'path': str(wave), 'audio_sha': sha,
                                     'generation_manifest': str(candidates[0]), 'generation_manifest_sha': digest(candidates[0])})
    return {'status': 'ready', 'mode': mode, 'references': references, 'generated': generated,
            'methods': sorted({g['method'] for g in generated}), 'source_audit_sha': digest(absolute(config['dataset_audit'])),
            'provenance': provenance,
            'meaning': 'pilot: historical Validation D1-D4; pilot_seven: registered common Validation10 x seven; main: frozen Test625 x seven'}
