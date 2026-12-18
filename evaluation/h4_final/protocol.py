"""Separate signed run, pinned parent results, cumulative Gemini history 129+."""
from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch
from evaluation.h4.common import ROOT,absolute,read,checked,digest,atomic,publish
from evaluation.h4_fix import protocol as base

DEFAULT=ROOT/'evaluation/h4_final/config.json'
BASE_SPEC=base.spec;BASE_PINS=base.source_pins;BASE_PROTECTED=base.protected
BASE_PREFLIGHT=base.preflight


def spec(path=DEFAULT):
    s=BASE_SPEC(path);root=absolute(s['output']);parent=absolute(s['comparison_parent'])
    if parent!=ROOT/'outputs/evaluation/h4_c_iofix_20261215_04':raise ValueError('AGENTS29 parent is fixed')
    if root.parent!=ROOT/'outputs/evaluation' or not root.name.startswith('h4_final_'):raise ValueError('Use a separate h4_final_ run')
    d=s['diagnostics']
    if not isinstance(d['enabled'],bool) or not isinstance(d['max_events'],int) or not 1000<=d['max_events']<=200000:raise ValueError('Invalid diagnostic memory bound')
    import math
    for key in ['heartbeat_seconds','stack_threshold_seconds','stack_interval_seconds']:
        if not isinstance(d[key],(float,int)) or not math.isfinite(d[key]) or not .005<=d[key]<=5:raise ValueError('Invalid diagnostic interval')
    return s


def source_pins():
    paths=list((ROOT/'evaluation/h4_final').glob('*.py'))+list((ROOT/'evaluation/h4_final').glob('*.js'))
    paths += [DEFAULT,ROOT/'scripts/final_h4_realtime_benchmark.py',ROOT/'scripts/run_h4_realtime_final.sh',ROOT/'scripts/diagnose_h4_final.py',ROOT/'scripts/check_h4_final_browser.py']
    return BASE_PINS()|{str(p):digest(p) for p in paths}


def parent_verification(s):
    from evaluation.h4_fix.compare import verify_results
    # Verify the unmodified parent's own contract, without final-source pins.
    with patch.object(base,'source_pins',BASE_PINS):
        v=verify_results(BASE_SPEC())
    if {x['method'] for x in v['cases'] if x['status']=='complete'}!={'D1','D2','D3','D4','V1'}:raise ValueError('AGENTS29 parent incomplete')
    if v['gemini_audit']['pending']:raise ValueError('Parent Gemini completion unresolved')
    return v


def history(s):
    parent=absolute(s['comparison_parent']);freeze=checked(parent/'freeze.json');path=parent/'gemini/state.json';v=read(path)
    h=freeze['history']
    if v['parent_count']!=h['count'] or v['parent_state_sha256']!=h['state_sha256'] or v['pending']:raise ValueError('Parent Gemini history invalid')
    if digest(h['path'])!=h['state_sha256']:raise ValueError('Original Gemini history changed')
    return {'path':str(path),'count':v['parent_count']+v['physical_requests'],'state_sha256':digest(path),
        'original_requests':v['parent_count'],'ag29_requests':v['physical_requests'],'prior_freeze_sha256':digest(parent/'freeze.json')}


def protected(s):
    parent=absolute(s['comparison_parent'])
    return BASE_PROTECTED(s)|{str(p):digest(p) for p in parent.rglob('*') if p.is_file()}


def preflight(s):
    parent=parent_verification(s)
    return BASE_PREFLIGHT(s)|{'ag29_verified_cases':len(parent['cases']),'player_context_ownership_fix':True,
        'diagnostics':s['diagnostics'],'audio_generation_fix':False,'unresolved':['D3 residual loss','V1 residual loss']}


def prepare(s):
    result=preflight(s);root=absolute(s['output']);root.mkdir(parents=True,exist_ok=True)
    if (root/'freeze.json').exists():base.require_freeze(base.config(s));return result|{'freeze':'existing'}
    if any(root.iterdir()):raise ValueError('New run must be empty before prepare')
    shutil.copyfile(absolute(s['comparison_parent'])/'selection.json',root/'selection.json')
    pins=source_pins();snapshot=root/'source_snapshot';snapshot.mkdir()
    for path,sha in pins.items():shutil.copyfile(path,snapshot/sha)
    publish(root/'freeze.json',{'schema':'h4_io_fix_freeze_v1','config':base.config(s),'sources':pins,'protected':protected(s),
        'selection_sha256':digest(root/'selection.json'),'history':history(s),
        'changes':['Same AGENTS29 generator/condition transforms/queue/buffer/timeout',
            'H4 player notification ownership/state check; active T5 formula unchanged',
            'Bounded memory-only diagnostic hooks; thread stacks contain no locals; flushed after audio'],
        'resume':'Reuse verified complete methods; explicitly retry incomplete cases as fresh 120s x 2, preserving prior logs'})
    atomic(root/'preflight.json',result);return result|{'freeze':'created'}


@contextmanager
def context():
    """Opt-in process-local overlays; original files and CLI remain untouched."""
    from contextlib import ExitStack
    import subprocess
    from evaluation.h4_fix import runner,runtime
    from .runtime import install
    real_popen=subprocess.Popen
    def popen(command,**kwargs):
        command=list(command)
        if 'scripts/fixed_h4_realtime_benchmark.py' in command:
            command[command.index('scripts/fixed_h4_realtime_benchmark.py')]='scripts/final_h4_realtime_benchmark.py'
        return real_popen(command,**kwargs)
    proxy=runner._SubprocessProxy(subprocess,popen)
    with ExitStack() as stack:
        for name,value in [('spec',spec),('source_pins',source_pins),('history',history),('protected',protected),('preflight',preflight),('prepare',prepare)]:stack.enter_context(patch.object(base,name,value))
        stack.enter_context(patch.object(runtime,'install',install))
        stack.enter_context(patch.object(runner,'history',history))
        stack.enter_context(patch.object(runner,'subprocess',proxy))
        yield
