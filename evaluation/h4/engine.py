"""Original inference and StyleEncoder; no cross-run response cache."""
import asyncio
import contextvars
import fcntl
import os
import json
from pathlib import Path
import subprocess
import threading
import time
import numpy as np
from .common import checked_parent, absolute, ROOT, read, atomic
from evaluation.h1.common import python_path

STAGES=contextvars.ContextVar('h4_stages',default=None)


def observe_music(music):
    for name,key in [('_embed_batch_text','musiccoca_text_total_ms'),('map_text_embeddings','mapper_ms')]:
        original=getattr(music,name)
        def wrapper(*args,_original=original,_key=key,**kwargs):
            t=time.perf_counter();v=_original(*args,**kwargs);stats=STAGES.get()
            if stats is not None:stats[_key]=stats.get(_key,0)+(time.perf_counter()-t)*1000
            return v
        setattr(music,name,wrapper)


class Direct:
    def __init__(self,c,method,folder):
        r=checked_parent(c);self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.log=(self.folder/'torch.log').open('a');self.lock=threading.Lock()
        self.p=subprocess.Popen([python_path(r['config']['python']['projection']),'-B','-m','evaluation.h4.direct_worker',method,str(os.getpid())],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        line=self.p.stdout.readline()
        if not line:raise RuntimeError('Direct worker failed to load; inspect torch.log')
        self.ready=json.loads(line)
    def infer(self,path):
        with self.lock:
            self.p.stdin.write(json.dumps({'path':str(path)})+'\n');self.p.stdin.flush()
            line=self.p.stdout.readline()
            if not line:raise RuntimeError('Direct worker stopped; inspect torch.log')
            result=json.loads(line)
            if result['status']!='complete':raise RuntimeError('Direct worker inference failed')
            return result
    def close(self):
        self.p.stdin.close()
        try:self.p.wait(15)
        except subprocess.TimeoutExpired:self.p.terminate();self.p.wait(15)
        self.log.close()


class Engine:
    def __init__(self,c,method,music,folder,events,*,allow_gemini=False,cap=None):
        self.c=c;self.method=method;self.music=music;self.folder=Path(folder);self.events=events
        self.r=checked_parent(c);self.m=self.r['models']['methods'][method];self.direct=None;self.backend=None
        self.allow_gemini=allow_gemini;self.cap=cap;self.backend_lock=asyncio.Lock()
        if method in ['V2','V3']:
            from evaluation.h3.adapters import local_identity
            events.emit('ollama_identity',identity=local_identity(self.r,method))
        self.mock_lookup={}
        if method=='V1' and c.get('mock_gemini',False):
            from .common import checked
            from magenta_rt.vlm import prepare_image
            import hashlib
            for row in checked(absolute(c['output'])/'selection.json')['rows']:
                key=hashlib.sha256(prepare_image(Path(row['image_path']).read_bytes())).digest()
                saved=read(absolute(self.r['config']['output'])/'pilot/conditions/V1'/(row['id']+'.json'))
                self.mock_lookup[key]=', '.join(saved['tags'])
        if method.startswith('D'):
            self.direct=Direct(c,method,self.folder/'direct')
            events.emit('direct_loaded',method=method,**self.direct.ready)
    async def vlm(self,jpeg):
        from magenta_rt.vlm import VlmBackend
        if self.method=='V1' and self.c.get('mock_gemini',False):
            # Local-side memory/CPU workload only; never report as API latency.
            import hashlib
            raw=self.mock_lookup.get(hashlib.sha256(jpeg).digest())
            if raw is None:raise ValueError('Mock requires one of the fixed Validation images')
            self.events.emit('mock_gemini_local_only',source='Saved Validation tags; zero API requests',raw=raw)
            return raw
        async with self.backend_lock:
            if self.method=='V1':
                if not self.allow_gemini or self.cap is None:raise ValueError('Gemini requires explicit flag and cap')
                import os
                if not os.environ.get('GEMINI_API_KEY'):raise ValueError('GEMINI_API_KEY missing')
                root=absolute(self.c['output'])/'gemini';root.mkdir(exist_ok=True);state_path=root/'state.json'
                while True:
                    with (root/'.lock').open('a') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        state=read(state_path) if state_path.exists() else {'physical_requests':0,'not_before':0}
                        if state['physical_requests']>=self.cap:raise RuntimeError('H4 Gemini cumulative cap reached')
                        wait=max(0,state['not_before']-time.time())
                        if not wait:
                            state['physical_requests']+=1
                            state['not_before']=time.time()+self.c['gemini']['timeout_seconds']+self.c['gemini']['min_interval_seconds']
                            atomic(state_path,state);break
                    self.events.emit('gemini_pacing_wait',seconds=wait)
                    wait_start=time.perf_counter();await asyncio.sleep(wait)
                    stats=STAGES.get()
                    if stats is not None:stats['gemini_pacing_wait_ms']=stats.get('gemini_pacing_wait_ms',0)+(time.perf_counter()-wait_start)*1000
            if self.backend is None and self.method!='V1':
                self.backend=VlmBackend(self.m['key'],host=self.r['config']['vlm']['ollama_host'],timeout=self.c['gemini']['timeout_seconds'])
            t=time.perf_counter()
            try:
                if self.method=='V1':
                    # Frozen H1 one-attempt SDK payload, no hidden SDK retries.
                    from evaluation.h1.performance.gemini_queue import infer_once
                    settings=dict(self.r['config']['vlm'],timeout_seconds=self.c['gemini']['timeout_seconds'])
                    result=await infer_once(self.m,jpeg,settings,root/'attempts'/(str(state['physical_requests']).zfill(8)+'.json'))
                    raw=result['raw']
                else:raw=await self.backend.infer(jpeg)
                self.events.emit('vlm_response',method=self.method,raw=raw,inference_ms=(time.perf_counter()-t)*1000,fresh_inference=True)
                return raw
            finally:
                stats=STAGES.get()
                if stats is not None:stats['vlm_api_ms']=(time.perf_counter()-t)*1000
                if self.method=='V1':
                    state['not_before']=time.time()+self.c['gemini']['min_interval_seconds'];atomic(state_path,state)
    async def raw_direct(self,data,sequence):
        path=self.folder/('input_'+str(sequence)+'.png');path.write_bytes(data)
        result=await asyncio.to_thread(self.direct.infer,path)
        stats=STAGES.get()
        if stats is not None:stats.update(result['stages'])
        z=np.asarray(result['value'],np.float32)
        if self.m['space']=='musiccoca_text_raw':
            z=await asyncio.to_thread(self.music.map_text_embeddings,z,seed=0,normalize=True)
        return z
    async def close(self):
        if self.backend is not None:await self.backend.close()
        if self.direct is not None:await asyncio.to_thread(self.direct.close)
        if self.method in ['V2','V3']:
            import httpx
            async with httpx.AsyncClient() as client:
                await client.post(self.r['config']['vlm']['ollama_host']+'/api/generate',json={'model':self.m['model'],'keep_alive':0},timeout=60)


def adopt(raw):
    from evaluation.h1.performance.tag_policy import first5
    from magenta_rt.vlm import parse_music_tags
    text=first5(raw)
    return list(parse_music_tags(text)),{'first5_applied':text!=raw,'effective_raw':text,'raw':raw}


async def static(c,method,folder,rows,*,allow_gemini=False,cap=None):
    from magenta_rt.musiccoca import MusicCoCa
    from magenta_rt.style_encoding import StyleEncoder
    from magenta_rt.vlm import prepare_image
    from types import SimpleNamespace
    from .common import Events,manifest
    from .gpu import Monitor
    events=Events(folder);monitor=Monitor(events,c['gpu_interval_seconds']);monitor.start()
    manifest(c,folder,{'phase':'A_condition_only','method':method,
        'cache':'Saved Validation tag stub; CPU pipeline only, zero API calls.' if c.get('mock_gemini') else 'Fresh VLM/image inference and text encoding every sample; no response cache. Model load/warm-up separately labelled.'})
    engine=None;encoder=None
    try:
        t=time.perf_counter();music=MusicCoCa(resource_dir=checked_parent(c)['models']['musiccoca']);observe_music(music)
        encoder=StyleEncoder(SimpleNamespace(embed_style=music.embed))
        engine=Engine(c,method,music,folder,events,allow_gemini=allow_gemini,cap=cap)
        events.emit('condition_models_constructed',load_ms=(time.perf_counter()-t)*1000)
        samples=[]
        count=c['static_warmup']+len(rows)*c['static_repeats']
        for i in range(count):
            row=rows[i%len(rows)];data=Path(row['image_path']).read_bytes();stats={};token=STAGES.set(stats)
            encoder.cache.clear();start=time.perf_counter();status='complete';error=None
            try:
                if method.startswith('V'):
                    t=time.perf_counter();jpeg=await asyncio.to_thread(prepare_image,data);stats['image_preprocess_ms']=(time.perf_counter()-t)*1000
                    raw=await engine.vlm(jpeg);t=time.perf_counter();tags,policy=adopt(raw);stats['tag_parse_ms']=(time.perf_counter()-t)*1000
                    # run_in_executor does not propagate ContextVars; copy explicitly.
                    ctx=contextvars.copy_context();emb=await asyncio.get_running_loop().run_in_executor(encoder.executor,ctx.run,encoder._encode,tuple(tags))
                    t=time.perf_counter();z=np.mean(emb,axis=0,dtype=np.float32);stats['embedding_mean_ms']=(time.perf_counter()-t)*1000
                else:z=await engine.raw_direct(data,i)
                t=time.perf_counter();rvq=music.tokenize(z).tolist();stats['rvq_ms']=(time.perf_counter()-t)*1000
                if len(rvq)!=12:raise ValueError('Expected RVQ12')
            except Exception as e:status='failed';error=type(e).__name__;rvq=None
            elapsed=(time.perf_counter()-start)*1000;STAGES.reset(token)
            # Explicit pacing is outside provider latency, and excluded below.
            pure=elapsed-stats.get('gemini_pacing_wait_ms',0)
            sample={'index':i,'image_id':row['id'],'warmup':i<c['static_warmup'],'status':status,'exception_type':error,
                'latency_ms':pure,'wall_ms':elapsed,'stages':stats,'rvq6':rvq[:6] if rvq else None,'rvq12':rvq,
                'fresh_inference':not c.get('mock_gemini',False),'mock_local_pipeline_only':c.get('mock_gemini',False)}
            samples.append(sample);events.emit('condition_sample',**sample)
            print('[H4 A]',method,i+1,'/',count,status,round(pure,2),'ms',flush=True)
        atomic(Path(folder)/'samples.json',samples)
    finally:
        if engine:await engine.close()
        if encoder:encoder.close()
        monitor.close();events.close()
