"""Reuse original real-browser case runner with revised child entry point."""
import os
from pathlib import Path
import signal
import subprocess
from evaluation.h4.common import absolute,atomic,read,digest
from .protocol import config,require_freeze,history


class _SubprocessProxy:
    """Override launch only; retain subprocess constants and exception types."""
    def __init__(self,module,popen):
        self._module=module
        self.Popen=popen

    def __getattr__(self,name):
        return getattr(self._module,name)


def plan(s,methods,cap=None):
    root=absolute(s['output']);h=history(s);state=root/'gemini/state.json'
    n=read(state)['physical_requests'] if state.exists() else 0
    done={v['method'] for v in inventory(s) if v['status']=='complete'}
    return {'methods':methods,'output':str(root),'schedule':config(s)['main'],'updates_per_method':48,
        'old_history_requests':h['count'],'this_run_requests':n,'cumulative_reserved':h['count']+n,
        'gemini_planned_without_retries':48 if 'V1' in methods and 'V1' not in done else 0,'gemini_cumulative_cap':cap,
        'remaining_physical_budget':cap-h['count']-n if cap is not None else None,
        'retry_policy':s['gemini_retry'],'real_inference':False,'pricing':'unknown; configured rates remain null'}


def inventory(s):
    root=absolute(s['output']);out=[]
    for p in sorted((root/'C').glob('*/orchestration.json')):
        value=read(p)
        for name,sha in value.get('files_sha256',{}).items():
            if digest(p.parent/name)!=sha:raise ValueError('Saved case changed: '+name)
        if value.get('gpu_events_sha256') and digest(root/'B'/p.parent.name/'events.jsonl')!=value['gpu_events_sha256']:raise ValueError('GPU trace changed')
        out.append(value)
    return out


def run(s,methods,config_path,*,allow_gemini=False,cap=None,retry_incomplete=False):
    c=config(s);require_freeze(c)
    if 'V1' in methods:
        if not allow_gemini or cap is None or not os.environ.get('GEMINI_API_KEY'):raise ValueError('Gemini requires --allow-gemini, cap and GEMINI_API_KEY')
        preview=plan(s,methods,cap)
        if preview['remaining_physical_budget']<preview['gemini_planned_without_retries']:raise ValueError('Insufficient cumulative budget for a fresh 48-update case; raise explicit cap')
    import evaluation.h4.orchestrate as old
    from .runtime import install
    install(c);children=[];real_subprocess=old.subprocess
    def popen(command,**kwargs):
        if 'scripts/h4_realtime_benchmark.py' in command:
            command=list(command);i=command.index('scripts/h4_realtime_benchmark.py');command[i]='scripts/fixed_h4_realtime_benchmark.py'
            command+=['--config',str(config_path)]
            if '--method' in command and command[command.index('--method')+1]=='V1':command+=['--allow-gemini','--max-gemini-requests',str(cap)]
        p=subprocess.Popen(command,**kwargs,start_new_session=True);children.append(p);return p
    old.subprocess=_SubprocessProxy(real_subprocess,popen)
    previous=signal.getsignal(signal.SIGTERM)
    def terminate(*args):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,terminate)
    root=absolute(c['output']);results=[]
    try:
        for m in methods:
            existing=[v for v in inventory(s) if v['method']==m]
            complete=[v for v in existing if v['status']=='complete']
            if complete:
                print('[H4 fixed]',m,'saved complete case reused',flush=True);results.append(complete[-1]);continue
            attempt=None
            if existing:
                if not retry_incomplete:raise ValueError('Incomplete case preserved for '+m+'; use --retry-incomplete to start a fresh 120s x 2 case')
                n=1
                while (root/'C'/('main_'+m+'_retry'+str(n).zfill(2))).exists():n+=1
                attempt='retry'+str(n).zfill(2)
            value=old.case(c,m,'main',attempt=attempt);results.append(value)
            atomic(root/'main_orchestration.json',{'status':'running','cases':inventory(s)})
            if value['status']!='complete':raise RuntimeError('Case failed; preserved logs. No automatic case retry.')
        atomic(root/'main_orchestration.json',{'status':'complete','cases':inventory(s),'selected_methods':methods})
        return {'status':'complete','methods':methods,'output':str(root)}
    finally:
        for p in children:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGINT);p.wait(15)
                except ProcessLookupError:pass
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(15)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(15)
        old.subprocess=real_subprocess;signal.signal(signal.SIGTERM,previous)
        # Keep the interrupted case and its original hashes, never splice audio.
        for p in (root/'C').glob('*/orchestration.json'):
            value=read(p)
            if value['status']=='running':value['status']='interrupted';atomic(p,value)
        atomic(root/'main_orchestration.json',{'status':'complete' if len(results)==len(methods) and all(v['status']=='complete' for v in results) else 'incomplete','requested_methods':methods,'cases':inventory(s)})
