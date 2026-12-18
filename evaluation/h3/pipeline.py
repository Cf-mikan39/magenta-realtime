"""Explicit H3 execution only. No H1 output writes or MRT2 generation imports."""
import fcntl
import json
import os
import uuid
from pathlib import Path
import shutil
import subprocess
from .common import *
from .protocol import contract, validate_contract
from .images import pilot_jobs, generate, inference_jobs, gallery
from .data import selection


LOCAL = ['V2','V3','D1','D2','D3','D4']


def dry_run(c, mode='test', methods=None, n=None):
    methods=methods or (list(METHODS) if mode=='test' else LOCAL)
    if mode=='pilot':
        images=c['pilot_primary_images']; primary=images*21; auxiliary=c['pilot_auxiliary_images']*51
        repeats=images*c['pilot_extra_clean_repeats']
    else:
        images=n or c['test_initial_images']; primary=images*21; auxiliary=c['test_auxiliary_images']*51; repeats=0
    jobs=images+primary+auxiliary+repeats
    root=absolute(c['output'])/('pilot' if mode=='pilot' else 'test'+str(images))
    cached={m:len(list((root/'raw'/m).glob('*.json'))) for m in methods}
    state=absolute(c['output'])/'gemini_queue/state.json'
    return {'mode':mode,'images':images,'primary_perturbations':primary,'auxiliary_perturbations':auxiliary,
            'clean_baselines':images,'extra_clean_repeats':repeats,'jobs_per_method':jobs,'methods':methods,
            'total_condition_jobs':jobs*len(methods),'gemini_request_upper_bound_without_retries':jobs if 'V1' in methods else 0,
            'gemini_min_interval_seconds':c['gemini']['min_interval_seconds'],
            'gemini_nominal_pacing_lower_bound_seconds':max(0,jobs-1)*c['gemini']['min_interval_seconds'] if 'V1' in methods else 0,
            'gemini_calls_already_reserved':read(state)['physical_requests'] if state.exists() else 0,
            'saved_raw_records':cached,'cache_count_interpretation':'File counts only until --verify checks signatures; no model inference',
            'output':str(root),'real_inference':False}


def verify_run(run):
    run=Path(run); plan=checked(run/'plan.json'); validate_contract(plan['contract'])
    for job in plan['jobs']:
        if digest(job['image']['path'])!=job['image']['image_sha256']:
            raise ValueError('Shared perturbation image changed')
    completion=checked(run/'complete.json')
    if completion['contract_fingerprint']!=plan['contract']['fingerprint']:
        raise ValueError('Completion contract differs')
    for relative,sha in completion['files'].items():
        path=(run/relative).resolve()
        if not path.is_relative_to(run.resolve()) or digest(path)!=sha:
            raise ValueError('Completed H3 artifact changed: '+str(path))
    return completion


def extension_allowed(c, previous):
    completion=verify_run(previous)
    result=read(Path(completion['analysis'])/'results.json')
    cells=[r for r in result['statistics'] if r['group']=='primary']
    if not cells: raise ValueError('No complete prior primary evaluation')
    criteria=c['extension']; reasons=[]
    if min(s['metrics']['embedding_jitter']['groups'] for s in cells)<criteria['minimum_groups']:
        reasons.append('effective group count below frozen minimum')
    for field,limit in [('embedding_jitter',criteria['jitter_ci_width']),('rvq_flip_rate',criteria['flip_ci_width'])]:
        if any(s['metrics'][field]['ci95'][1]-s['metrics'][field]['ci95'][0]>limit for s in cells):
            reasons.append(field+' CI width exceeds frozen threshold')
    if not reasons: raise ValueError('Frozen uncertainty criterion does not permit expansion')
    return reasons


def launch(python, run, worker, config_file):
    logs=Path(run)/'logs'; logs.mkdir(exist_ok=True)
    command=[python_path(python),'-B',str(ROOT/'scripts/h3_stability_benchmark.py'),'--worker',worker,
             '--run-root',str(run),'--execute','--config',str(config_file)]
    print('[H3] Worker '+worker+' started',flush=True)
    env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
         'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1',
         'WANDB_MODE':'disabled','WANDB_DISABLED':'true','XLA_PYTHON_CLIENT_PREALLOCATE':'false'}
    if worker=='style' or worker.startswith('vlm'): env['CUDA_VISIBLE_DEVICES']=''
    with (logs/(worker+'.log')).open('a') as log:
        proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
        try:
            for line in proc.stdout: log.write(line); log.flush(); print(line,end='',flush=True)
            code=proc.wait()
        except BaseException:
            proc.terminate(); proc.wait(timeout=30); raise
    if code: raise RuntimeError('H3 worker failed: '+worker+'; inspect '+str(logs/(worker+'.log')))
    print('[H3] Worker '+worker+' complete',flush=True)


def run(c, config_file, mode, methods, *, execute=False, allow_test=False, allow_gemini=False, request_cap=None, extend_to=None):
    if not execute: raise ValueError('--execute required for real inference')
    if not methods or set(methods)-set(METHODS) or len(set(methods))!=len(methods): raise ValueError('Invalid methods')
    if mode=='test' and (not allow_test or methods!=list(METHODS)):
        raise ValueError('Test requires --allow-test and all seven methods')
    if 'V1' in methods and (not allow_gemini or request_cap is None or not os.environ.get('GEMINI_API_KEY')):
        raise ValueError('Gemini requires --allow-gemini, --max-gemini-requests and GEMINI_API_KEY')
    root=absolute(c['output']); root.mkdir(parents=True,exist_ok=True)
    with (root/'.execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        print('[H3] Execution plan: '+json.dumps(dry_run(c,mode,methods,extend_to)|{'gemini_cumulative_cap':request_cap},ensure_ascii=False),flush=True)
        p=contract(c); r=h1(c); n=c['test_initial_images']
        previous=None; reasons=[]
        if mode=='test':
            frozen=checked(root/'freeze.json')
            if frozen['contract']!=p: raise ValueError('H3 freeze differs; never auto-refreeze')
            if digest(root/'pilot/complete.json')!=frozen['pilot_completion_sha']: raise ValueError('Frozen Pilot changed')
            if extend_to is not None:
                n=extend_to; criteria=c['extension']
                if n not in range(c['test_initial_images']+criteria['increment'],criteria['maximum']+1,criteria['increment']):
                    raise ValueError('Unsupported extension count')
                previous=root/('test'+str(n-criteria['increment'])); reasons=extension_allowed(c,previous)
            ordered=selection(c,r); selected=ordered[:n]
            images=[]
            from .augmentations.adapter import conditions
            for i,row in enumerate(selected):
                requested=conditions(c,'primary')
                if i<c['test_auxiliary_images']: requested+=conditions(c,'auxiliary',include_clean=False)
                images+=generate(c,[row],requested,root/'test_images')
            jobs=inference_jobs(images,0)
        else:
            images=pilot_jobs(c,r); jobs=inference_jobs(images,c['pilot_extra_clean_repeats'])
        folder=root/('pilot' if mode=='pilot' else 'test'+str(n))
        folder.mkdir(exist_ok=True)
        plan={'contract':p,'mode':mode,'methods':methods,'jobs':jobs,'test_count':n if mode=='test' else None,
              'extension_reasons':reasons,'previous_run':str(previous) if previous else None,
              'no_mrt2_generation':True,'gemini_scheduler':'10s H3 queue, outside original H1 settings'}
        publish(folder/'plan.json',plan)
        if (folder/'complete.json').exists(): return verify_run(folder)
        gallery(images,folder/'images.html')
        if previous:
            old=checked(previous/'plan.json')
            if old['contract']!=p or old['methods']!=methods: raise ValueError('Extension parent differs')
            old_jobs={j['key']:j for j in old['jobs']}; new_jobs={j['key']:j for j in jobs}
            if any(new_jobs.get(key)!=job for key,job in old_jobs.items()): raise ValueError('Extension changes previously evaluated jobs')
            for directory in ['raw','styles']:
                for method in methods:
                    for key in old_jobs:
                        source=previous/directory/method/(key+'.json'); target=folder/directory/method/(key+'.json')
                        if target.exists():
                            if digest(target)!=digest(source): raise ValueError('Copied extension cache differs')
                        else:
                            target.parent.mkdir(parents=True,exist_ok=True)
                            with source.open('rb') as src,target.open('xb') as dst: shutil.copyfileobj(src,dst)
        # Immutable response/condition records describe when they were acquired.
        # Separate per-invocation logs report reuse without relabelling hits as
        # current model inference, including copied extension prefixes.
        from .adapters import raw_path,validate_raw
        before={}
        for method in methods:
            before[method]=0
            for job in jobs:
                path=raw_path(folder,method,job)
                if path.exists():
                    validate_raw(checked(path),method,job); before[method]+=1
        state=root/'gemini_queue/state.json'; api_before=read(state)['physical_requests'] if state.exists() else 0
        execution_id=uuid.uuid4().hex
        logs=folder/'logs'; logs.mkdir(exist_ok=True)
        atomic(logs/(execution_id+'_cache_before.json'),{'verified_raw_reuse':before,'jobs_per_method':len(jobs),
              'current_inference_pending':{m:len(jobs)-before[m] for m in methods},'gemini_reserved_before':api_before})
        if 'V1' in methods:
            from .requests import Queue
            from .adapters import vlm_worker
            queue=Queue(root/'gemini_queue',c['gemini'],request_cap)
            vlm_worker(folder,'V1',queue)
        for method in ['V2','V3']:
            if method in methods: launch(r['config']['python']['mrt2'],folder,'vlm_'+method,config_file)
        for kind,members in [('clip',['D1','D3']),('imagebind',['D2','D4'])]:
            if set(methods)&set(members): launch(r['config']['python']['projection'],folder,'direct_'+kind,config_file)
        launch(r['config']['python']['mrt2'],folder,'style',config_file)
        print('[H3] Aggregating saved conditions (no music/audio models)',flush=True)
        if (folder/'report_stage.json').exists():
            report=checked(folder/'report_stage.json'); out=Path(report['analysis'])
            if digest(out/'results.json')!=report['results_sha']: raise ValueError('Existing report changed')
        else:
            launch(c['python_report'],folder,'report',config_file)
            out=Path(checked(folder/'report_stage.json')['analysis'])
        completion={'status':'complete','contract_fingerprint':p['fingerprint'],'methods':methods,
                    'jobs_per_method':len(jobs),'analysis':str(out),'gemini_actual_requests_in_assistant_pilot':0 if mode=='pilot' and 'V1' not in methods else None,
                    'files':{str(f.relative_to(folder)):digest(f) for f in folder.rglob('*')
                             if f.is_file() and 'logs' not in f.relative_to(folder).parts and f!=folder/'complete.json'}}
        publish(folder/'complete.json',completion)
        api_after=read(state)['physical_requests'] if state.exists() else 0
        atomic(logs/(execution_id+'_cache_after.json'),{'status':'complete','raw_reused':before,
              'new_raw_results_this_invocation':{m:len(jobs)-before[m] for m in methods},
              'gemini_physical_requests_this_invocation':api_after-api_before})
        return verify_run(folder)
