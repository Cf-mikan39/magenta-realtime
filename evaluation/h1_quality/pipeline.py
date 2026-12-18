"""Explicit prepare/run/verify; no inference on dry-run or report."""
import contextlib
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys

from .common import absolute, atomic, BACKENDS, config, digest, identity, python_path, read, source_pins
from .environment import assets, require_idle_gpu
from .inputs import enumerate_inputs, audit_inputs
from .records import checked


def preflight(c, *, include_inputs=True):
    result=assets(c) | {'real_evaluation':False,'h1_inference_started':False}
    if include_inputs:
        manifest=enumerate_inputs(c,progress=lambda message:None,verify_generation_files=False)
        result['input_manifest']={k:manifest[k] for k in ('images','generated','references','methods','annotation_groups','excluded_image_id')}
        result['individual_audio_sha_checked']=False
        result['individual_sha_check_mode']='--dry-run'
    return result


def dry_run(c):
    audit=preflight(c,include_inputs=False)
    manifest=enumerate_inputs(c)
    waves=audit_inputs(manifest,c['audio'])
    root=absolute(c['output'])
    contract={'config':c,'asset_lock_sha256':audit['asset_lock_sha256'],
              'sources':source_pins(),'manifest_sha256':identity(manifest)}
    signature=identity(contract)
    freeze={'schema':'h1_quality_freeze_v1','contract':contract,'signature':signature,
            'audio_audit_sha256':identity(waves),'real_evaluation':False}
    atomic(root/'input_manifest.json',manifest,immutable=True)
    atomic(root/'input_audio_audit.json',waves,immutable=True)
    atomic(root/'freeze.json',freeze,immutable=True)
    for path,sha in contract['sources'].items():
        target=root/'source_snapshot'/sha
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as out,Path(path).open('rb') as source:
                shutil.copyfileobj(source,out)
    result=audit | {'status':'ready','signature':signature,'images':624,'generated':4368,'references':624,
                    'annotation_groups':manifest['annotation_groups'],'input_sha_verified':True,
                    'input_audio_audited':True,'excluded_image_id':manifest['excluded_image_id']}
    atomic(root/'dry_run.json',result,immutable=True)
    return result


def frozen(c, *, validate_assets=False):
    root=absolute(c['output'])
    value=read(root/'freeze.json')
    contract=value['contract']
    if (value['signature']!=identity(contract) or contract['config']!=c or
        contract['sources']!=source_pins() or
        contract['asset_lock_sha256']!=digest(absolute(c['asset_lock']))):
        raise ValueError('Frozen quality protocol changed; preserve results and use a new reviewed output')
    manifest=read(root/'input_manifest.json')
    if identity(manifest)!=contract['manifest_sha256']:
        raise ValueError('Frozen input manifest changed')
    for path,sha in manifest['source_pins'].items():
        if digest(path)!=sha:
            raise ValueError('Parent H1 artifact changed: '+path)
    if validate_assets:
        preflight(c,include_inputs=False)
    return value,manifest


def selected_rows(manifest, category):
    values=[r for r in manifest['rows'] if r['category']==category]
    expected=4368 if category=='generated' else 624
    if len(values)!=expected:
        raise ValueError('Frozen input set incomplete')
    return values


def verify(c, backends=BACKENDS, category='generated', *, check_audio=True):
    freeze,manifest=frozen(c)
    root=absolute(c['output'])
    result={'status':'complete','signature':freeze['signature'],'category':category,
            'backends':{},'model_inferences':0}
    for backend in backends:
        rows=selected_rows(manifest,category)
        directory=root/'scores'/category/backend
        expected={row['sample_id']+'.json' for row in rows}
        if directory.exists() and {p.name for p in directory.glob('*.json')}-expected:
            raise ValueError('Unrecognized/duplicate score artifacts')
        complete=0
        for row in rows:
            path=directory/(row['sample_id']+'.json')
            if path.exists():
                checked(path,freeze['signature'],backend,row,check_audio=check_audio)
                complete+=1
        result['backends'][backend]={'completed':complete,'expected':len(rows),'missing':len(rows)-complete}
        if complete!=len(rows):
            result['status']='incomplete'
    return result


def run(c, config_path, backends, category, *, execute, resume=False, batch_size=None):
    if not execute:
        raise ValueError('Real H1 scoring requires --execute; use --dry-run for preparation')
    frozen(c,validate_assets=True)
    root=absolute(c['output'])
    if not resume and any((root/'scores'/category/b).exists() for b in backends):
        raise ValueError('Existing results: add --resume to reuse identical verified scores')
    lock=absolute(c['gpu_lock'])
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for backend in backends:
            require_idle_gpu()
            args=[python_path(c['backends'][backend]['python']),'-B','-m','evaluation.h1_quality.worker',
                  '--config',str(Path(config_path).resolve()),'--backend',backend,'--category',category,
                  '--execute']
            if batch_size is not None:
                args+=['--batch-size',str(batch_size)]
            print('[H1 quality] starting',backend,category,flush=True)
            code=subprocess.call(args,cwd=absolute('.'))
            if code:
                raise RuntimeError('Quality worker failed; completed scores preserved: '+backend)
    return verify(c,backends,category)


def smoke(c, config_path, backends, device):
    # Synthetic signal only. A smoke worker never reads the H1 input manifest.
    preflight(c,include_inputs=False)
    lock=absolute(c['gpu_lock'])
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        if device=='cuda':
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for backend in backends:
            if device=='cuda':
                require_idle_gpu()
            args=[python_path(c['backends'][backend]['python']),'-B','-m','evaluation.h1_quality.worker',
                  '--config',str(Path(config_path).resolve()),'--backend',backend,'--smoke','--device',device]
            subprocess.run(args,cwd=absolute('.'),check=True)
    return {'status':'complete','scope':'synthetic signal load/I-O smoke only','backends':list(backends),
            'h1_audio_inferences':0,'quality_validity_evidence':False}
