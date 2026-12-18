"""Strict AGENTS20 completion adapter. Never falls back to historical clips."""
from pathlib import Path
import numpy as np
from evaluation.h1.common import absolute, read, digest, identity, verify_files, METHODS


def conditioning(clip, frames):
    a = clip['actual_conditioning']
    offset = a['offset']
    style = clip['rvq12'][:6] + [-1] * 6
    if (len(clip['rvq12']) != 12 or a['init_calls'] != 1 or a['streaming_steps'] != frames or
        a['style_before_offset'] != style or a['mask_positions'] != list(range(6, 12)) or
        a['mask_value'] != -1 or a['masked_reserved_value'] != offset - 1 or
        a['initial_state'] != 'state=None; original _jit_init_state called exactly once'):
        raise ValueError('Fresh streaming state/style mask proof mismatch')
    positive = [t + offset for t in style] + [offset - 1] * 129 + [20, 24, 12]
    if (a['positive'] != positive or a['cfg_tokens'] != [20, 24, 12] or
        a['negative']['musiccoca'] != [offset - 1] * 12 + positive[12:] or
        a['negative']['notes'] != positive):
        raise ValueError('Notes/drums/CFG conditioning differs from common MRT2 path')
    expected = {'temperature': [1.1], 'top_k': [50], 'classifier_free_guidance_scale_musiccoca': [1.6],
                'classifier_free_guidance_scale_notes': [2.4]}
    if set(a['constants']) != set(expected) or any(not np.allclose(a['constants'][k], v, rtol=0, atol=2e-7) for k, v in expected.items()):
        raise ValueError('Actual generation constants differ')


def manifests(c, mode, selected):
    root = absolute(c['pilot_seven_run'] if mode == 'pilot_seven' else c['main_run'])
    n = 10 if mode == 'pilot_seven' else 625
    if not (root / 'summary.json').exists():
        return {'status': 'pending_input', 'reason': 'Complete registered AGENTS20 ' + mode + ' required',
                'expected_reference': n, 'expected_generated': n * 7, 'expected_total': n * 8}, None
    summary, p = read(root / 'summary.json'), read(root / 'plan.json')
    reg = read(root.parent / 'registration.json')
    from evaluation.h1.pipeline import config_parts
    configured = config_parts(absolute(c['generation_config_file']))
    if reg['signature'] != identity({k: v for k, v in reg.items() if k != 'signature'}):
        raise ValueError('Generation registration fingerprint mismatch')
    if reg['config'] != configured or reg['models'] != configured['models']:
        raise ValueError('Generation configuration/model differs from registered common protocol')
    if reg.get('static_scope') == 'validation_only':
        raise ValueError('A preparation-only plan cannot register real generation')
    wanted_mode = 'pilot' if mode == 'pilot_seven' else 'main'
    expected = {**reg, 'mode': wanted_mode, 'selected': selected, 'methods': list(METHODS), 'frames': 500, 'seconds': 20}
    if p != expected or summary.get('mode') != wanted_mode or summary.get('status') != 'complete' or summary.get('registration') != reg['signature'] or summary.get('clip_count') != n * 7:
        raise ValueError('Incomplete/mixed registration, selected IDs, methods or generation settings')
    if len(selected) != n or len({r['id'] for r in selected}) != n:
        raise ValueError('Wrong common Pilot/Main ID count')
    split = 'val' if mode == 'pilot_seven' else 'test'
    if any(r['split'] != split for r in selected) or reg['dataset']['sets']['pilot' if mode == 'pilot_seven' else 'main'] != selected:
        raise ValueError('Split/group manifest differs from registration')
    if read(root.parent / ('pilot_images.json' if mode == 'pilot_seven' else 'main_images.json')) != selected:
        raise ValueError('Registered image list changed')
    if (root.parent / 'vlm_prompt.txt').read_text() != configured['vlm']['prompt']:
        raise ValueError('Registered VLM prompt changed')
    for path, sha in reg['sources'].items():
        if digest(path) != sha:
            raise ValueError('Registered generation source/asset changed: ' + path)
    verify_files(root, summary['files'])
    if summary['files'].get('plan.json') != digest(root / 'plan.json'):
        raise ValueError('Plan not sealed in completion manifest')
    clips = {}
    import soundfile as sf
    for row in selected:
        for method in METHODS:
            name = 'audio/' + row['id'] + '_' + method + '_seed0.json'
            path = root / name
            if summary['files'].get(name) != digest(path):
                raise ValueError('Audio manifest missing from sealed completion')
            clip = read(path)
            if (clip['status'] != 'complete' or clip['registration'] != reg['signature'] or
                clip['image_id'] != row['id'] or clip['method'] != method or clip['generation_seed'] != 0 or
                clip['parameter_seed'] != 42 or clip['generation'] != configured['generation'] or
                clip['checkpoint'] != configured['models']['methods'][method] or
                clip['mrt2_checkpoint_sha256'] != configured['models']['mrt2_sha256'] or
                clip['gain'] != 1. or clip['original'] is not True):
                raise ValueError('Per-clip ID/seed/config/checkpoint/output contract mismatch')
            conditioning(clip, 500)
            wave = (root / clip['wav']).resolve()
            if not wave.is_relative_to(root.resolve()) or summary['files'].get(clip['wav']) != clip['wav_sha256'] or digest(wave) != clip['wav_sha256']:
                raise ValueError('WAV path/checksum/seal mismatch')
            info = sf.info(wave)
            if (info.samplerate, info.channels, info.frames, info.subtype) != (48000, 2, 960000, 'FLOAT'):
                raise ValueError('Expected original stereo 48kHz FLOAT 20s WAV')
            clips[row['id'], method] = (root, path, clip)
    return {'status': 'ready', 'generation_registration': reg['signature'], 'generation_config_sha': identity(configured),
            'generation_config_file_sha': digest(absolute(c['generation_config_file'])),
            'completion_sha': digest(root / 'summary.json')}, clips
