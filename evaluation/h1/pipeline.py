"""Static registration and sequential explicit-run workers for H1."""
import importlib.metadata
import os
import subprocess
import sys
import traceback
from .common import *
from .data import inventory,training_index,museva_manifest

def config_parts(path):
    c=read(path)
    for key in ('models','audio_analysis','listening'):
        c[key]=read(absolute(c[key+'_file']))
    from magenta_rt.vlm import INSTRUCTION,MODELS
    if c['vlm']['prompt']!=INSTRUCTION:raise ValueError('Main prompt must match the frozen practical system')
    if c['vlm']['aggregation']!='per_tag_mapper_mean':raise ValueError('Main H1 requires per-tag Mapper mean; joint-text is a separate ablation')
    if c['vlm']['request_options']!={'temperature':0,'seed':42,'num_predict':256,'think':False,'gemini_thinking':'minimal'}:
        raise ValueError('Request settings must match the existing practical VLM backend')
    if (c['listening']['policy']!='global_gain' or c['listening']['normalize_individual_loudness'] is not False or
        not 0<c['listening']['peak_target']<1):raise ValueError('Main listening policy must be one global attenuation')
    if c['seeds']!=[0]:raise ValueError('Current MRT2 supports generation Seed0 only; other seed sets require a separately validated adapter')
    if set(c['models']['methods'])!=set(METHODS):raise ValueError('Exactly seven main methods required')
    for method in ('V1','V2','V3'):
        m=c['models']['methods'][method]
        if list(MODELS[m['key']])!=[m['provider'],m['model']]:raise ValueError('VLM model differs from current system')
    from projection.pilot_inputs import GENERATION
    if c['generation']!=GENERATION or c['seconds']!=20 or c['main_count']!=625:raise ValueError('Main generation/Test625 contract changed')
    if c['pilot_count']!=10:raise ValueError('Use the existing fixed ten Val Pilot images')
    for k in ('output','cache','dataset_audit','diagnostic_output'):
        p=absolute(c[k])
        if not p.is_relative_to(ROOT/'outputs/evaluation'):raise ValueError('New H1 outputs must be under outputs/evaluation')
    return c

def model_sources(c):
    sources={}
    def pin(p,expected=None):
        p=absolute(p);sha=digest(p)
        if expected and sha!=expected:raise ValueError('Pinned model/source SHA mismatch: '+str(p))
        sources[str(p)]=sha
    for m in c['models']['methods'].values():
        if 'checkpoint' in m:pin(m['checkpoint'],m['sha256'])
    for name,sha in c['models']['musiccoca_assets'].items():pin(absolute(c['models']['musiccoca'])/name,sha)
    pin(c['models']['mrt2_checkpoint'],c['models']['mrt2_sha256'])
    # Cache-contract model identities give exact local weight/preprocess SHAs.
    tm=read(absolute(c['text_run'])/'evaluation/text/text_metrics.json')
    for kind in ('clip','imagebind'):
        contract=tm['checkpoints'][kind]['image_contract'];location=absolute(c['models']['image_weights'][kind])
        for weight in contract['weights']:pin(location/weight['file'] if location.is_dir() else location,weight['sha256'])
        pin('projection/encoders.py',contract['adapter_sha256'])
    for m in c['models']['methods'].values():
        if m.get('manifest'):
            pin(m['manifest'],m['manifest_sha256'])
            manifest=read(absolute(m['manifest']));base=absolute(c['models']['ollama_root'])
            pin(base/'blobs'/manifest['config']['digest'].replace(':','-'),manifest['config']['digest'].split(':')[1])
            for layer in manifest['layers']:
                f=base/'blobs'/layer['digest'].replace(':','-')
                if not f.is_file() or f.stat().st_size!=layer['size']:raise ValueError('Missing Ollama layer')
                pin(f,layer['digest'].split(':')[1])
    if c['audio_analysis']['clap']['enabled']:
        cp=c['audio_analysis']['clap']
        if not cp['weights'] or not cp['sha256_files']:raise ValueError('CLAP must have pinned local weights')
        for name,sha in cp['sha256_files'].items():pin(absolute(cp['weights'])/name,sha)
    for pattern in ('evaluation/h1/*.py','evaluation/h1/configs/*.json','scripts/h1_multimodal_benchmark.py','scripts/run_h1_multimodal_benchmark.sh',
                    'magenta_rt/vlm.py','magenta_rt/visual_session.py','magenta_rt/visual_conditioning.py','magenta_rt/musiccoca.py','magenta_rt/audio.py',
                    'magenta_rt/jax/*.py','projection/model.py','projection/inference.py','projection/direct_text_training.py','projection/encoders.py',
                    'projection/pilot_runtime.py','projection/pilot_inputs.py','projection/direct_text_data.py','projection/direct_text_cache.py',
                    'projection/training.py','projection/tracking.py','projection/config.py','magenta_rt/live_compat.py','examples/pilot_listening/*'):
        for f in ROOT.glob(pattern):
            if f.is_file():pin(f)
    return sources

def verify_model_sources(plan):
    for p,sha in plan['sources'].items():
        if digest(p)!=sha:raise ValueError('Registered source changed: '+p)

def inspect_role(role):
    packages={'mrt2':['numpy','Pillow','soundfile','resampy','jax','flax','ai-edge-litert','httpx','google-genai'],
              'projection':['torch','torchvision','transformers','imagebind','numpy']}[role]
    result={'python':sys.version,'executable':sys.executable,'packages':{p:importlib.metadata.version(p) for p in packages}}
    if role=='projection':
        from projection.training import load_checkpoint
        from projection.direct_text_training import load_text_checkpoint
        cfg=read(ROOT/'evaluation/h1/configs/models.json');result['checkpoints']={}
        for name in ('D1','D2','D3','D4'):
            m=cfg['methods'][name]
            cp=(load_checkpoint if m['space']=='musiccoca_audio' else load_text_checkpoint)(absolute(m['checkpoint']))
            if cp['epoch']!=m['epoch'] or cp['output_space']!=m['space'] or cp['config']['training_output_normalization']!='none':
                raise ValueError('Checkpoint epoch/space/normalization mismatch')
            result['checkpoints'][name]={'epoch':cp['epoch'],'space':cp['output_space'],'image_encoder':cp['image_contract']['name'],
                'dataset_fingerprint':cp['dataset_fingerprint']}
    return result

def preflight(c,validation_only=False):
    sources=model_sources(c)
    audit=absolute(c['dataset_audit'])/'dataset.json'
    if audit.exists():
        dataset=read(audit)
        if dataset.get('fingerprint')!=identity({k:v for k,v in dataset.items() if k!='fingerprint'}):raise ValueError('Static dataset audit fingerprint mismatch')
        for p,sha in dataset['source']['metadata'].items():
            if validation_only and Path(p).parent.name!='valid':continue
            if digest(p)!=sha:raise ValueError('Dataset metadata changed since static audit')
        # Source files must retain size/mtime AND their audited fingerprint.
        for row in (dataset['sets']['pilot'] if validation_only else dataset['sets']['main']+dataset['sets']['pilot']):
            for kind in ('image','audio'):
                p=Path(row[kind+'_path']);s=p.stat()
                if [s.st_size,s.st_mtime_ns]!=row[kind+'_stat']:raise ValueError('Audited media changed; use a new dataset audit output')
    else:
        if validation_only:raise ValueError('Existing static dataset audit required; preparation must not scan Test')
        dataset=museva_manifest(c,training_index(c))
        for row in dataset['sets']['main']+dataset['sets']['pilot']:
            for kind in ('image','audio'):
                s=Path(row[kind+'_path']).stat();row[kind+'_stat']=[s.st_size,s.st_mtime_ns]
        dataset['fingerprint']=identity(dataset)
        folder=absolute(c['dataset_audit']);folder.mkdir(parents=True,exist_ok=True);save(audit,dataset)
    if dataset['main_count']!=625 or dataset['main_split']!='test' or dataset['pilot_split']!='val':raise ValueError('Wrong evaluation split/count')
    env={}
    script=ROOT/'scripts/h1_multimodal_benchmark.py'
    for role,p in c['python'].items():
        r=subprocess.run([python_path(p),'-B',str(script),'--inspect-role',role],capture_output=True,text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''},timeout=120)
        if r.returncode:raise RuntimeError(role+' environment inspection failed: '+r.stderr[-1200:])
        env[role]=__import__('json').loads(r.stdout)
    pending=[]
    if not c['vlm']['external_api_approved']:pending.append('External Gemini image-transfer/usage conditions not acknowledged in Config')
    if not os.environ.get('GEMINI_API_KEY'):pending.append('GEMINI_API_KEY is not set (value never logged)')
    if not c['audio_analysis']['clap']['enabled']:pending.append('Independent audio/genre/mood/reference scoring unavailable: pinned CLAP not configured')
    plan={'schema':'h1_v1','config':c,'models':c['models'],'dataset':dataset,'sources':sources,'environments':env,
        'preprocess':{'implementation':'magenta_rt.vlm.prepare_image','max_side':1024,'format':'JPEG','quality':85,'exif_transpose':True},
        'counts':{'smoke_images':1,'smoke_clips':2,'pilot_images':10,'pilot_clips':70,'main_images':625,'main_clips':4375,
                  'pilot_api_requests':10,'main_api_requests':625,'main_max_api_transport_attempts':625*c['vlm']['max_transport_attempts']},
        'pending':pending,'main_use':'MUSE-VA Test evaluation only; no teacher creation/model or prompt tuning',
        'evaluation_status':{'technical_audio':'implemented','reference_audio_clap':'available when pinned local CLAP is enabled',
                             'image_music_independent':'unavailable; no independent image/audio evaluator configured',
                             'perceptual_scores':'unrated; not required for technical completion'}}
    if validation_only:plan['static_scope']='validation_only'
    plan['signature']=identity(plan)
    return plan

def registration(c,plan=None):
    if plan and plan.get('static_scope')=='validation_only':raise ValueError('Preparation-only plan cannot register generation')
    root=absolute(c['output']);file=root/'registration.json'
    if file.exists():
        p=read(file)
        if p['signature']!=identity({k:v for k,v in p.items() if k!='signature'}):raise ValueError('Registration signature mismatch')
        if p['config']!=c:raise ValueError('Config changed after preregistration; use a new benchmark output')
        if read(root/'main_images.json')!=p['dataset']['sets']['main'] or read(root/'pilot_images.json')!=p['dataset']['sets']['pilot']:
            raise ValueError('Registered image list changed')
        if (root/'vlm_prompt.txt').read_text()!=c['vlm']['prompt']:raise ValueError('Registered VLM prompt changed')
        verify_model_sources(p)
        return p
    if plan is None:plan=preflight(c)
    root.mkdir(parents=True,exist_ok=False)
    save(file,plan)
    with (root/'vlm_prompt.txt').open('x') as f:f.write(c['vlm']['prompt'])
    save(root/'main_images.json',plan['dataset']['sets']['main']);save(root/'pilot_images.json',plan['dataset']['sets']['pilot'])
    return plan

def run(c,mode):
    p=registration(c)
    # Review/key is an execution prerequisite, not part of model identity.
    if not (c['vlm']['external_api_approved'] or os.environ.get('H1_ALLOW_GEMINI')=='1') and mode!='smoke':raise ValueError('Review Gemini image-transfer/dataset conditions and set H1_ALLOW_GEMINI=1 (or acknowledge in Config before registration)')
    if mode!='smoke' and not os.environ.get('GEMINI_API_KEY'):raise ValueError('GEMINI_API_KEY missing; no request made')
    if mode=='main':
        previous=read(absolute(c['output'])/'pilot/summary.json')
        if previous['status']!='complete' or previous['registration']!=p['signature']:raise ValueError('Matching complete Pilot required before Main')
        verify_files(absolute(c['output'])/'pilot',previous['files'])
    root=absolute(c['output'])/mode
    if (root/'summary.json').exists():
        s=read(root/'summary.json');verify_files(root,s['files'])
        if s['status']!='complete' or s['registration']!=p['signature']:raise ValueError('Different/incomplete run')
        print('Verified complete run; no inference',root);return
    if mode in ('pilot','main') and absolute(c['reports'][mode]).exists():raise FileExistsError('Primary H1 report exists; use fresh output/report paths')
    if root.exists():raise FileExistsError('Partial run preserved; use a new output Config; VLM/Direct caches prevent repeated successful inference')
    root.mkdir()
    for folder in ('conditions','embeddings','rvq','audio','audio_analysis','metrics','listening','reports','logs'):(root/folder).mkdir()
    methods=['V2','D1'] if mode=='smoke' else list(METHODS)
    selected=p['dataset']['sets']['main' if mode=='main' else 'pilot'][:1 if mode=='smoke' else None]
    active={**p,'mode':mode,'selected':selected,'methods':methods,'frames':50 if mode=='smoke' else 500,'seconds':2 if mode=='smoke' else 20}
    save(root/'plan.json',active)
    try:
        jobs=[('vlm',m,'mrt2') for m in methods if m.startswith('V')]+[('project',m,'projection') for m in methods if m.startswith('D')]
        jobs += [('generate',None,'mrt2')]
        if c['audio_analysis']['clap']['enabled']:jobs+=[('clap',None,'projection')]
        jobs += [('aggregate',None,'mrt2')]
        for stage,method,role in jobs:
            verify_model_sources(p)
            cmd=[python_path(c['python'][role]),'-B',str(ROOT/'scripts/h1_multimodal_benchmark.py'),'--worker',stage,'--run-root',str(root),'--explicit-real-worker']
            if method:cmd+=['--method',method]
            with (root/'logs'/(stage+'_'+str(method)+'.log')).open('x') as log:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
            if result.returncode:raise RuntimeError('Stage failed: '+stage+' '+str(method)+'; see sanitized worker logs')
            if stage in ('vlm','project'):
                folder=root/('conditions' if stage=='vlm' else 'embeddings')/method
                for row in selected:
                    item=read(folder/(row['id']+'.json'))
                    if item.get('status')!='complete' or item.get('id')!=row['id'] or item.get('image_sha256')!=row['image_sha256']:
                        raise RuntimeError('Worker exited without complete per-image artifacts')
            elif stage=='generate':
                from .analysis import load_clips
                load_clips(active,root)
            elif stage=='clap':
                if read(root/'metrics/independent.json').get('status')!='complete':raise RuntimeError('Independent evaluation incomplete')
        if not (root/'reports/completion.json').exists():raise RuntimeError('Aggregation did not complete')
        verify_model_sources(p)
        files={str(f.relative_to(root)):digest(f) for f in root.rglob('*') if f.is_file() and 'logs' not in f.relative_to(root).parts}
        save(root/'summary.json',{'status':'complete','registration':p['signature'],'mode':mode,'clip_count':len(selected)*len(methods),
            'files':files,'meaning':'generation/technical analysis complete; missing independent/perceptual scores remain unassessed',
            'primary_report':{'path':str(absolute(c['reports'][mode])),'sha256':digest(absolute(c['reports'][mode]))} if mode in ('pilot','main') else None})
    except BaseException as exc:
        atomic(root/'logs/failure.json',{'status':'failed','error_type':type(exc).__name__,
            'message':str(exc) if isinstance(exc,(ValueError,RuntimeError,FileExistsError)) else 'Inspect stage and sanitized logs','traceback_types_only':type(exc).__name__})
        raise
