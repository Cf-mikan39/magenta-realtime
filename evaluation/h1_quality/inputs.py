"""Read-only join against completed H1 manifests and the authorized exclusion."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import numpy as np
import soundfile as sf

from .common import METHODS, absolute, digest, read
from .audio import from_array


def enumerate_inputs(c, progress=print, *, verify_generation_files=True):
    root = absolute(c['h1_audio_evaluation'])
    complete = read(root/'complete.json')
    for name in ('plan.json', 'amendment.json'):
        if digest(root/name) != complete['files'][name]:
            raise ValueError('H1 completed input artifact changed: ' + name)
    plan, amendment = read(root/'plan.json'), read(root/'amendment.json')
    if complete['status'] != 'complete' or complete['contract'] != plan['contract']:
        raise ValueError('H1 audio evaluation is incomplete or mixed')
    if (plan['input_amendment'] != complete['input_amendment'] or
        plan['input_amendment']['sha256'] != amendment['sha256'] or
        amendment['effective_counts'] != {'references':624,'generated':4368,'total':4992}):
        raise ValueError('Common624 exclusion amendment differs')
    policy = plan['contract']['config']['preprocessing']
    if policy['gain'] != c['audio']['gain'] or policy['seconds'] != 20:
        raise ValueError('Existing H1 fixed gain/interval differs')
    source = plan['input']
    refs, generated = source['references'], source['generated']
    ids = {r['image_id'] for r in refs}
    if (len(ids) != 624 or len(refs) != 624 or len(generated) != 4368 or
        Counter(r['method'] for r in generated) != Counter({m:624 for m in METHODS}) or
        amendment['excluded_image_id'] in ids):
        raise ValueError('Expected exactly common624 x seven methods')
    generation = absolute(c['h1_generation'])
    registration = read(generation.parent/'registration.json')
    summary = read(generation/'summary.json')
    registered_ids = {r['id'] for r in registration['dataset']['sets']['main']}
    if (registered_ids != ids | {amendment['excluded_image_id']} or
        summary['status'] != 'complete' or summary['clip_count'] != 4375 or
        summary['registration'] != registration['signature'] or
        source['provenance']['completion_sha'] != digest(generation/'summary.json')):
        raise ValueError('Common624 does not match original Test625 generation')
    seen, ref_by = set(), {r['image_id']:r for r in refs}
    rows = []
    for category, values in [('generated',generated),('reference',refs)]:
        for original in values:
            row = {k:original[k] for k in ('image_id','sample_id','method','annotation_group_id',
                                           'path','audio_sha','split','dataset')}
            row['category'] = category
            row['common624'] = True
            key = (row['image_id'],row['method'])
            if key in seen or row['image_id'] not in ids or row['split'] != 'test':
                raise ValueError('Duplicate, foreign ID or split mismatch')
            seen.add(key)
            if row['annotation_group_id'] != ref_by[row['image_id']]['annotation_group_id']:
                raise ValueError('Annotation-group mismatch')
            if category == 'generated':
                path = Path(original['generation_manifest'])
                if verify_generation_files:
                    raw=path.read_bytes()
                    clip_sha=hashlib.sha256(raw).hexdigest()
                    if clip_sha != original['generation_manifest_sha']:
                        raise ValueError('Generation manifest changed')
                    clip = json.loads(raw)
                    if (clip['image_id'] != row['image_id'] or clip['method'] != row['method'] or
                        clip['registration'] != registration['signature'] or
                        clip['wav_sha256'] != row['audio_sha'] or clip['status'] != 'complete' or
                        (generation/clip['wav']).resolve() != Path(row['path']).resolve() or
                        summary['files'].get(clip['wav']) != row['audio_sha'] or
                        summary['files'].get(str(path.relative_to(generation))) != clip_sha):
                        raise ValueError('Generation identity/checksum/seal mismatch')
                else:
                    # Preflight checks the sealed mapping only. Dry-run below
                    # separately opens/hashes every clip manifest and WAV.
                    clip_sha=original['generation_manifest_sha']
                    clip={'registration':original['generation_registration'],
                          'generation_seed':original['generation_seed']}
                    if (clip['registration']!=registration['signature'] or
                        summary['files'].get(str(path.relative_to(generation)))!=clip_sha or
                        summary['files'].get(str(Path(row['path']).relative_to(generation)))!=row['audio_sha']):
                        raise ValueError('Sealed input mapping differs')
                row.update(generation_manifest=str(path), generation_manifest_sha=clip_sha,
                           generation_manifest_id=clip['registration'],
                           generation_seed=clip['generation_seed'])
            rows.append(row)
            if len(rows)%500==0:
                progress(f'[H1 quality manifest] {len(rows)}/4992 checked')
    provenance = {str(root/name):digest(root/name) for name in ('complete.json','plan.json','amendment.json')}
    provenance.update({str(generation/'summary.json'):digest(generation/'summary.json'),
                       str(generation.parent/'registration.json'):digest(generation.parent/'registration.json')})
    return {'rows': sorted(rows,key=lambda r:(r['category'],r['image_id'],r['method'])),
            'excluded_image_id': amendment['excluded_image_id'],
            'source_pins': provenance, 'generated':4368, 'references':624,
            'images':624,'methods':list(METHODS),
            'annotation_groups':len({r['annotation_group_id'] for r in refs})}


def audit_one(row, policy):
    if digest(row['path']) != row['audio_sha']:
        raise ValueError('Audio file SHA mismatch: ' + row['sample_id'])
    with sf.SoundFile(row['path']) as f:
        header = {'sample_rate':f.samplerate,'channels':f.channels,'frames':len(f),'subtype':f.subtype}
        if len(f) < 20*f.samplerate:
            raise ValueError('Audio shorter than 20s')
        wave = f.read(20*f.samplerate,dtype='float32',always_2d=True)
    if row['category'] == 'generated' and header != {'sample_rate':48000,'channels':2,'frames':960000,'subtype':'FLOAT'}:
        raise ValueError('Generated format differs')
    audits = {backend:from_array(wave,header['sample_rate'],policy,backend)[1]
              for backend in ('muq','audiobox')}
    return {'sample_id':row['sample_id'],'category':row['category'],'method':row['method'],
            'header':header,'audio_sha':row['audio_sha'],'audit':audits}


def audit_inputs(manifest, policy, progress=print):
    result=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, audit in enumerate(pool.map(lambda row:audit_one(row,policy),manifest['rows']),1):
            result.append(audit)
            if index%200 == 0 or index == len(manifest['rows']):
                progress(f'[H1 quality SHA/audio audit] {index}/{len(manifest["rows"])}')
    return result
