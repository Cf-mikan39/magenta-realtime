"""Sequential real trials, explicit GPU cleanup and externally sampled peaks."""
import asyncio
import json
from pathlib import Path
import signal
import subprocess
import time
import httpx
from .common import ROOT,absolute,atomic,Events,checked_parent,digest
from .gpu import GPU,Monitor
from evaluation.h1.common import python_path


def wait_idle(timeout=90):
    gpu=GPU();end=time.monotonic()+timeout
    while time.monotonic()<end:
        value=gpu.sample()
        if not value['processes']:return value
        time.sleep(.5)
    raise RuntimeError('GPU has live compute processes; not running overlapping experiments')


def browser_command(c,phase,folder):
    return [python_path(c['python_browser']),'-B','-m','evaluation.h4.browser',phase,str(folder)]


def case(c,method,phase,attempt=None):
    root=absolute(c['output']);name=phase+'_'+method+('_'+attempt if attempt else '');folder=root/'C'/name;mem=root/'B'/name
    if (folder/'orchestration.json').exists():
        existing=json.loads((folder/'orchestration.json').read_text())
        for path,sha in existing.get('files_sha256',{}).items():
            if digest(folder/path)!=sha:raise ValueError('Saved H4 case changed: '+path)
        return existing
    if folder.exists() and any(folder.iterdir()):raise RuntimeError('Partial H4 case exists; preserve and select a new run directory')
    wait_idle();folder.mkdir(parents=True,exist_ok=True)
    e=Events(mem);mon=Monitor(e,c['gpu_interval_seconds']);mon.start()
    log=(folder/'launch.log').open('w');p=None;out={'method':method,'phase':phase,'folder':str(folder),'status':'running'}
    atomic(folder/'orchestration.json',out)
    try:
        command=[python_path(checked_parent(c)['config']['python']['mrt2']),'-B','scripts/h4_realtime_benchmark.py','--server','--execute','--method',method,'--phase',phase,'--output',str(folder)]
        p=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        out['server_pid']=p.pid;atomic(folder/'orchestration.json',out)
        base='http://'+c['server']['host']+':'+str(c['server']['port'])
        start=time.monotonic();last=0
        while True:
            if p.poll() is not None:raise RuntimeError('Server stopped during initialization, exit '+str(p.returncode))
            try:
                response=httpx.get(base+'/api/health',timeout=1)
                if response.status_code==200:break
            except httpx.HTTPError:pass
            if time.monotonic()-start>900:raise RuntimeError('H4 server startup timeout')
            if time.monotonic()-last>15:
                print('[H4]',name,'loading MRT2 / condition models',round(time.monotonic()-start),'s',flush=True);last=time.monotonic()
            time.sleep(.5)
        out['startup_seconds']=time.monotonic()-start
        if phase=='pilot':
            from .backend import run
            print('[H4]',name,'Backend Pilot starting',flush=True)
            asyncio.run(run(c,method,phase))
            out['backend_complete']=True
        print('[H4]',name,'Browser',phase,'starting',flush=True)
        with (folder/'browser_driver.log').open('w') as blog:
            child=subprocess.Popen(browser_command(c,phase,folder),cwd=ROOT,stdout=blog,stderr=subprocess.STDOUT)
            browser_start=time.monotonic();last_progress=browser_start
            while child.poll() is None:
                time.sleep(1)
                if time.monotonic()-last_progress>=15:
                    print('[H4]',name,'Browser elapsed',round(time.monotonic()-browser_start),'s / scheduled audio',c[phase]['seconds']*c[phase]['repeats'],'s',flush=True)
                    last_progress=time.monotonic()
        out['browser_exit_code']=child.returncode
        if child.returncode:raise RuntimeError('Browser measurement failed; inspect browser_driver.log')
        out['status']='complete'
    except Exception as exc:
        out['status']='failed';out['exception_type']=type(exc).__name__;out['reason']=str(exc)
    finally:
        if p and p.poll() is None:
            p.send_signal(signal.SIGINT)
            try:p.wait(30)
            except subprocess.TimeoutExpired:p.terminate();p.wait(20)
        if p:out['server_exit_code']=p.returncode
        log.close();mon.close();e.close()
        logs=[folder/'launch.log',folder/'direct/torch.log']
        text='\n'.join(path.read_text(errors='replace') for path in logs if path.exists()).lower()
        out['oom_message_detected']=any(s in text for s in ['out of memory','cuda_error_out_of_memory','resource_exhausted'])
        out['files_sha256']={str(path.relative_to(folder)):digest(path) for path in folder.rglob('*') if path.is_file() and path!=folder/'orchestration.json'}
        out['gpu_events_sha256']=digest(mem/'events.jsonl')
        atomic(folder/'orchestration.json',out)
        try:wait_idle()
        except Exception as exc:out['cleanup_error']=str(exc);atomic(folder/'orchestration.json',out)
    print('[H4]',name,out['status'],out.get('reason',''),flush=True)
    return out


def run(c,phase):
    from .analysis import aggregate,require_freeze
    if phase=='main':require_freeze(c)
    root=absolute(c['output']);methods=['MRT2']+c['local_methods'];results=[]
    if phase=='pilot' and not (root/'B/idle/events.jsonl').exists():
        wait_idle();e=Events(root/'B/idle');mon=Monitor(e,c['gpu_interval_seconds']);mon.start();time.sleep(5);mon.close();e.close()
    for m in methods:
        value=case(c,m,phase);results.append(value)
        if value['status']=='failed':
            # Preserve failed attempt and all raw logs; explicit second inventory entry.
            results.append(case(c,m,phase,attempt='retry01'))
        aggregate(c)
        atomic(root/(phase+'_orchestration.json'),{'status':'running','cases':results})
    value={'status':'complete' if all(r['status']=='complete' for r in results) else 'complete_with_failures','cases':results,'gemini_real_requests':0}
    atomic(root/(phase+'_orchestration.json'),value);aggregate(c)
    return value


def overhead(c):
    """Original producer control, same WebSocket consumer, GPU settings unchanged."""
    root=absolute(c['output']);folder=root/'overhead/control';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'orchestration.json').exists():return json.loads((folder/'orchestration.json').read_text())
    wait_idle();log=(folder/'launch.log').open('w')
    command=[python_path(checked_parent(c)['config']['python']['mrt2']),'-B','scripts/h4_realtime_benchmark.py',
        '--server','--execute','--method','MRT2','--instrumentation-off','--output',str(folder)]
    p=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);value={'status':'running'}
    try:
        base='http://'+c['server']['host']+':'+str(c['server']['port']);start=time.monotonic()
        while True:
            if p.poll() is not None:raise RuntimeError('Overhead server exited')
            try:
                if httpx.get(base+'/api/health',timeout=1).status_code==200:break
            except httpx.HTTPError:pass
            if time.monotonic()-start>900:raise RuntimeError('Overhead startup timeout')
            time.sleep(.5)
        from .backend import run as backend_run
        asyncio.run(backend_run(c,'MRT2','pilot'));value['status']='complete'
    except Exception as e:value={'status':'failed','reason':str(e)}
    finally:
        if p.poll() is None:p.send_signal(signal.SIGINT)
        p.wait(30);log.close();wait_idle();atomic(folder/'orchestration.json',value)
    from .analysis import events
    control=events(folder);observed=events(root/'C/pilot_MRT2')
    compare={}
    for name,rows in [('off',control),('on',[r for r in observed if r.get('trial')=='backend_pilot_0'])]:
        values=[r['data']['generation_ms_mean_10s'] for r in rows if r['event']=='server_message' and r['data'].get('type')=='metrics' and r['data']['sequence']>=250]
        hashes=[r['sha256'] for r in rows if r['event']=='pcm_hash']
        compare[name]={'rolling_10s_generation_ms':sum(values)/len(values) if values else None,'measurements':len(values),'first_10_pcm_sha256':hashes[:10]}
    compare['first_10_frames_bitwise_equal']=bool(compare['off']['first_10_pcm_sha256']) and compare['off']['first_10_pcm_sha256']==compare['on']['first_10_pcm_sha256']
    compare['meaning']='Separate 60s runs; original 10s rolling generation timer, GPU/clock/socket instrumentation common to both. Difference includes run-to-run variation; not a causal overhead estimate.'
    atomic(root/'overhead/comparison.json',compare)
    return compare
