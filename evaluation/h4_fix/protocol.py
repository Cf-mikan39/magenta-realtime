"""Fixed IO-revision contract and read-only preservation of parent results."""
from pathlib import Path
import shutil
from evaluation.h4.common import config as original_config,absolute,read,checked,atomic,publish,digest,ROOT
from evaluation.h4.analysis import source_pins as original_sources,verify as original_verify
DEFAULT=ROOT/'evaluation/h4_fix/config.json'


def spec(path=DEFAULT):
    s=read(path)
    if s['schema']!='h4_io_fix_v1':raise ValueError('Unknown IO revision')
    root=absolute(s['output']);baseline=absolute(s['baseline'])
    if root==baseline or root.is_relative_to(baseline) or baseline.is_relative_to(root):raise ValueError('Separate output required')
    review=ROOT/'outputs/evaluation/h4_review_20261215_01'
    if root==review or root.is_relative_to(review) or review.is_relative_to(root):raise ValueError('Separate review output required')
    if s['direct_methods']!=['D1','D2','D3','D4']:raise ValueError('Direct methods changed')
    retry=s['gemini_retry']
    if not isinstance(retry['max_attempts_per_image'],int) or isinstance(retry['max_attempts_per_image'],bool) or not 1<=retry['max_attempts_per_image']<=10:raise ValueError('Invalid attempt bound')
    import math
    for k in ['base_backoff_seconds','max_backoff_seconds','max_wait_seconds_per_image']:
        if not isinstance(retry[k],(int,float)) or not math.isfinite(retry[k]) or retry[k]<=0:raise ValueError('Invalid retry delay')
    return s


def config(s):
    c=checked(absolute(s['baseline'])/'freeze.json')['config']
    if c!=original_config():raise ValueError('Original H4 config changed')
    return c|{'output':s['output'],'io_fix':s}


def source_pins():
    files=list((ROOT/'evaluation/h4_fix').glob('*.py'))+[ROOT/'evaluation/h4_fix/config.json',ROOT/'scripts/fixed_h4_realtime_benchmark.py',ROOT/'scripts/run_h4_realtime_fixed.sh']
    # Also pin the actual producer/session/UI sources, not only H4 wrappers.
    original=checked(absolute(original_config()['output'])/'C/main_D1/manifest.json')['sources']
    for path,sha in original.items():
        if digest(path)!=sha:raise ValueError('Original measured runtime source changed: '+path)
    return original|original_sources()|{str(p):digest(p) for p in files}


def history(s):
    path=absolute(s['baseline'])/'gemini/state.json';v=read(path)
    return {'path':str(path),'count':v['physical_requests'],'state_sha256':digest(path)}


def protected(s):
    baseline=absolute(s['baseline']);paths=[baseline/'freeze.json',baseline/'selection.json',baseline/'gemini/state.json']
    for path in baseline.rglob('*'):
        if path.is_file() and ('source_snapshot' not in path.parts):paths.append(path)
    review=ROOT/'outputs/evaluation/h4_review_20261215_01'
    paths.extend(p for p in review.rglob('*') if p.is_file())
    return {str(p):digest(p) for p in paths}


def preflight(s):
    c=config(s);checked(absolute(s['baseline'])/'selection.json')
    original_verify(original_config())
    images=checked(absolute(s['baseline'])/'selection.json')['rows']
    for row in images:
        if digest(row['image_path'])!=row['image_sha256']:raise ValueError('Selected image changed')
    return {'status':'ready','output':str(absolute(s['output'])),'history':history(s),'schedule':c['main'],
        'server':c['server'],'images':[r['id'] for r in images],'direct_methods':s['direct_methods'],'direct_async_image_write':True,
        'gemini_io_thread':True,'source_sha256':source_pins(),'real_inference':False,'new_api_requests':0,'main_executed':False}


def prepare(s):
    result=preflight(s);root=absolute(s['output']);root.mkdir(parents=True,exist_ok=True)
    path=root/'freeze.json'
    if path.exists():require_freeze(config(s));return result|{'freeze':'existing'}
    if any(p.name not in ['preflight.json'] for p in root.iterdir()):raise ValueError('Nonempty new run without freeze')
    shutil.copyfile(absolute(s['baseline'])/'selection.json',root/'selection.json')
    pins=source_pins();snapshot=root/'source_snapshot';snapshot.mkdir()
    for p,sha in pins.items():shutil.copyfile(p,snapshot/sha)
    publish(path,{'schema':'h4_io_fix_freeze_v1','config':config(s),'sources':pins,'protected':protected(s),
        'selection_sha256':digest(root/'selection.json'),'history':history(s),
        'changes':['Direct image write in thread; original paths and inference order','Gemini one-attempt adapter and journals in dedicated I/O executor; bounded explicit retries audited'],
        'resume':'completed methods reused; interrupted case retained and explicitly retried as a fresh 2-trial case; no partial audio splicing'})
    atomic(root/'preflight.json',result);return result|{'freeze':'created'}


def require_freeze(c):
    root=absolute(c['output']);v=checked(root/'freeze.json')
    if v['config']!=c or v['sources']!=source_pins():raise ValueError('IO-fix sources/config changed after freeze; use a new run')
    if digest(root/'selection.json')!=v['selection_sha256']:raise ValueError('Fixed images changed')
    for p,sha in v['protected'].items():
        if digest(p)!=sha:raise ValueError('Protected parent result changed: '+p)
    return v
