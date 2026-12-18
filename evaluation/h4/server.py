"""Optional H4 overlays around the actual Linux WebUI, producer and FIFO."""
import asyncio
import collections
import contextvars
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
import time
import numpy as np
from .common import ROOT, Events, absolute, checked_parent, manifest, atomic
from .engine import Engine, STAGES, observe_music, adopt
from .gpu import Monitor

SEQ=contextvars.ContextVar('h4_sequence',default=None)


def original_web():
    spec=importlib.util.spec_from_file_location('h4_original_web',ROOT/'scripts/jax_realtime_web.py')
    web=importlib.util.module_from_spec(spec);spec.loader.exec_module(web);return web


class Runtime:
    def __init__(self,c,method,folder,mrt,*,allow_gemini=False,cap=None):
        self.c=c;self.method=method;self.folder=Path(folder);self.mrt=mrt
        self.events=Events(folder);self.monitor=Monitor(self.events,c['gpu_interval_seconds']);self.monitor.start()
        self.engine=None if method=='MRT2' else Engine(c,method,mrt._style_model,folder,self.events,allow_gemini=allow_gemini,cap=cap)
        self.styles={};self.applied=set();self.local=threading.local();self.last_generated=None
        self.frame_counter=0;self.trial_results={};self.row_sequence={};self.ring=None
        observe_music(mrt._style_model)
        original_tokenize=mrt._style_model.tokenize
        def tokenize(*args,**kwargs):
            t=time.perf_counter();value=original_tokenize(*args,**kwargs)
            frame=getattr(self.local,'frame',None)
            if frame is not None:frame.update(t2_rvq=time.perf_counter(),rvq_ms=(time.perf_counter()-t)*1000)
            return value
        mrt._style_model.tokenize=tokenize
        original_build=mrt._build_conditioning
        def build(*args,**kwargs):
            value=original_build(*args,**kwargs);frame=getattr(self.local,'frame',None)
            if frame is not None:
                frame['rvq6']=list(args[0])[:6];frame['t3']=time.perf_counter()
                seq=frame['sequence']
                key=(self.events.trial,seq)
                if seq is not None and key not in self.applied:
                    self.applied.add(key);self.events.emit('t2_rvq_t3',sequence=seq,frame_id=frame['frame_id'],rvq6=frame['rvq6'],t2_rvq=frame.get('t2_rvq'),t3=frame['t3'])
            return value
        mrt._build_conditioning=build
        manifest(c,folder,{'phase':'C_real_webui','method':method,
            'generation_path':'Original _run_stream, JaxRealtimeProducer.run, _send_audio, FIFO and original WebUI/AudioWorklet with measurement-only overlays.',
            'direct_extension':'H4-only Direct dispatch on original visual upload and latest-pending queue; original bytes, registered Encoder/Projection/Mapper.',
            'timing':'T2_embedding separate; actual RVQ completion and conditioning build produce T2_RVQ/T3 on generation thread; no redundant tokenization.',
            'model_load_start_is_before_manifest':True})
        self.events.emit('server_ready',method=method)

    def bindings(self,web):
        rt=self
        BaseConditioning=web.VisualConditioning
        class Conditioning(BaseConditioning):
            def _publish(self):
                snap=super()._publish();seq=SEQ.get()
                if seq is not None:
                    rt.styles[id(snap.style)]=seq
                    rt.events.emit('t2_embedding',sequence=seq,revision=snap.revision)
                return snap
        BaseEncoder=web.StyleEncoder
        class Encoder(BaseEncoder):
            async def encode(self,texts):
                stages=STAGES.get();hits=sum(t in self.cache for t in texts)
                ctx=contextvars.copy_context();t=time.perf_counter()
                value=await asyncio.get_running_loop().run_in_executor(self.executor,ctx.run,self._encode,tuple(texts))
                if SEQ.get() is not None:rt.events.emit('style_encode',sequence=SEQ.get(),elapsed_ms=(time.perf_counter()-t)*1000,cache_hits=hits,text_count=len(texts),stages=stages)
                return value
        BaseSession=web.VisualSession
        class Backend:
            def __init__(self,*args,**kwargs):pass
            async def infer(self,jpeg):
                raw=await rt.engine.vlm(jpeg);tags,policy=adopt(raw)
                rt.events.emit('tag_policy',**policy,tags=tags)
                return policy['effective_raw']
            async def close(self):pass
        class Session(BaseSession):
            def __init__(self,*args,**kwargs):
                kwargs['backend_factory']=Backend
                super().__init__(*args,**kwargs)
            def submit(self,data,generation,sequence):
                if self.pending is not None:rt.events.emit('queue_replaced',sequence=self.pending[2],replaced_by=sequence)
                super().submit(data,generation,sequence)
                rt.events.emit('t1',sequence=sequence,generation=generation,image_sha256=hashlib.sha256(data).hexdigest())
            async def _apply(self,text,generation,sequence,started):
                token=SEQ.set(sequence);stats={};stage_token=STAGES.set(stats)
                try:return await super()._apply(text,generation,sequence,started)
                finally:STAGES.reset(stage_token);SEQ.reset(token)
            async def _run(self):
                if not rt.method.startswith('D'):return await super()._run()
                while True:
                    await self.event.wait();self.event.clear();job,self.pending=self.pending,None
                    if job is None:continue
                    kind,generation,sequence,data,model=job
                    if generation!=self.generation or not self.enabled:continue
                    started=time.perf_counter();token=SEQ.set(sequence);st=STAGES.set({})
                    try:
                        await self.send_json({'type':'visual_processing','generation':generation,'sequence':sequence})
                        async with self.inference_lock:z=await rt.engine.raw_direct(data,sequence)
                        if self.closed or generation!=self.generation or not self.enabled:
                            rt.events.emit('stale_condition',sequence=sequence);continue
                        self.conditioning.set_visual(np.asarray(z)[None,:]);self.tags=('Direct '+rt.method,)
                        await self.send_json({'type':'visual_applied',**self.state(),'sequence':sequence,
                            'elapsed_ms':(time.perf_counter()-started)*1000,'prompt_revision':self.conditioning.get().revision})
                    except Exception as exc:
                        rt.events.emit('condition_error',sequence=sequence,exception_type=type(exc).__name__)
                        await self.send_json({'type':'visual_error',**self.state(),'sequence':sequence,'message':type(exc).__name__})
                    finally:SEQ.reset(token);STAGES.reset(st)
        BaseProducer=web.JaxRealtimeProducer
        class Proxy:
            def __init__(self,mrt):self.mrt=mrt
            def __getattr__(self,key):return getattr(self.mrt,key)
            def generate(self,**kwargs):
                rt.frame_counter+=1;frame={'frame_id':rt.frame_counter,'sequence':rt.styles.get(id(kwargs.get('style')))}
                rt.local.frame=frame;t=time.perf_counter();value=self.mrt.generate(**kwargs)
                frame.update(compute_ms=(time.perf_counter()-t)*1000,state_reset=kwargs.get('state') is None)
                rt.last_generated=frame;rt.local.frame=None
                rt.events.emit('audio_generated',**frame)
                return value
        class Producer(BaseProducer):
            def __init__(self,**kwargs):kwargs['mrt']=Proxy(kwargs['mrt']);super().__init__(**kwargs)
        BaseRing=web.StereoRingBuffer
        class Ring(BaseRing):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs);self.meta=collections.deque();self.last_read=None;rt.ring=self
            def write(self,samples,timeout=None):
                with self._condition:
                    success=super().write(samples,timeout)
                    if success:self.meta.append(dict(rt.last_generated))
                    else:rt.events.emit('audio_write_timeout',frame_id=rt.last_generated['frame_id'])
                    return success
            def read(self,*args,**kwargs):
                with self._condition:
                    value=super().read(*args,**kwargs);samples,missing=value
                    self.last_read=self.meta.popleft() if missing==0 and self.meta else None
                    if missing:rt.events.emit('server_underrun',missing_samples=missing)
                    return value
        original_run=web._run_stream
        class Socket:
            def __init__(self,ws):self.ws=ws;self.count=0
            def __getattr__(self,key):return getattr(self.ws,key)
            async def send_json(self,data):
                if data.get('type') in ['hello','stream_started','visual_applied','visual_error','error','metrics']:
                    rt.events.emit('server_message',data=data)
                return await self.ws.send_json(data)
            async def send_bytes(self,data):
                self.count+=1
                if self.count<=10:rt.events.emit('pcm_hash',index=self.count,sha256=hashlib.sha256(data).hexdigest())
                meta=dict(rt.ring.last_read) if rt.ring and rt.ring.last_read else {'sequence':None,'frame_id':None}
                rt.events.emit('t4_send',**meta)
                await self.ws.send_json({'type':'h4_frame',**meta})
                return await self.ws.send_bytes(data)
        async def run_stream(**kwargs):
            kwargs['websocket']=Socket(kwargs['websocket']);return await original_run(**kwargs)
        if self.c.get('instrumentation',True):
            web.VisualConditioning=Conditioning;web.StyleEncoder=Encoder;web.VisualSession=Session
            web.JaxRealtimeProducer=Producer;web.StereoRingBuffer=Ring
        web._run_stream=run_stream

    async def close(self):
        if self.engine:await self.engine.close()
        self.monitor.close();self.events.close()


def overlay_app_js(text):
    old="playerNode.port.postMessage({ type: 'audio', buffer: data }, [data]);"
    if text.count(old)!=1:raise ValueError('Original audio forwarding changed')
    text=text.replace(old,"playerNode.port.postMessage({ type: 'audio', buffer: data, h4: window.__h4NextFrame }, [data]);")
    text=text.replace('function handleControlMessage(message) {',"function handleControlMessage(message) {\n if(message.type==='h4_frame'){ window.__h4NextFrame=message; return; }\n window.__h4Control?.(message);")
    text=text.replace("playerNode.port.onmessage = ({ data }) => {","playerNode.port.onmessage = ({ data }) => {\n if(data.type==='h4_played'){ window.__h4Played?.(data,audioContext); return; }\n window.__h4Metrics?.(data);")
    return text+"\nimport { installH4 } from '/h4/harness.js'; installH4({start,stop,visualInput});\n"


def overlay_worklet(text):
    text=text.replace('this.chunks.push(chunk);','chunk.h4=data.h4; this.chunks.push(chunk);')
    text=text.replace('const available = chunk.length / 2 - this.chunkOffset;',"if(this.chunkOffset===0 && chunk.h4) this.port.postMessage({type:'h4_played',frame:chunk.h4,contextTime:currentTime+outputOffset/sampleRate,currentFrame});\n      const available = chunk.length / 2 - this.chunkOffset;")
    text=text.replace('left.fill(0);','let h4Missing=0; const h4WasPlaying=this.playing;\n    left.fill(0);')
    text=text.replace('const copied = this.copyToOutput(left, right);','this.h4EverPlayed=true; const copied = this.copyToOutput(left, right); h4Missing=left.length-copied;')
    text=text.replace('this.renderQuanta += 1;',"if(!this.playing && !h4WasPlaying) h4Missing=left.length;\n    if(this.h4EverPlayed) this.h4MissingSamples=(this.h4MissingSamples||0)+h4Missing;\n    else this.h4StartupSamples=(this.h4StartupSamples||0)+h4Missing;\n    this.renderQuanta += 1;")
    text=text.replace("type: 'metrics',","type: 'metrics', h4MissingSamples:this.h4MissingSamples||0, h4StartupSamples:this.h4StartupSamples||0, contextTime:currentTime,")
    return text


def application(c,method,folder,*,allow_gemini=False,cap=None):
    from magenta_rt import MagentaRT2Jax
    from fastapi.responses import Response,FileResponse
    from starlette.requests import Request
    r=checked_parent(c);web=original_web();g=r['config']['generation'];t=time.perf_counter()
    from .common import digest
    if digest(r['models']['mrt2_checkpoint'])!=r['models']['mrt2_sha256']:raise ValueError('MRT2 checkpoint differs from H1')
    for name,sha in r['models']['musiccoca_assets'].items():
        if digest(Path(r['models']['musiccoca'])/name)!=sha:raise ValueError('MusicCoCa asset changed')
    mrt=MagentaRT2Jax(checkpoint=r['models']['mrt2_checkpoint'],**g)
    rt=Runtime(c,method,folder,mrt,allow_gemini=allow_gemini,cap=cap);rt.events.emit('mrt2_loaded',load_ms=(time.perf_counter()-t)*1000)
    rt.bindings(web)
    app=web.create_app(mrt=mrt,model_name=g['size'],buffer_frames=c['server']['buffer_frames'],prime_frames=c['server']['prime_frames'],apple_live_parity=True,
        ollama_host=r['config']['vlm']['ollama_host'])
    # Serve overlays only in the explicitly launched H4 server.
    @app.middleware('http')
    async def overlays(request,call_next):
        if request.url.path=='/static/app.js':return Response(overlay_app_js((web.WEB_ROOT/'app.js').read_text()),media_type='text/javascript')
        if request.url.path=='/static/audio-worklet.js':return Response(overlay_worklet((web.WEB_ROOT/'audio-worklet.js').read_text()),media_type='text/javascript')
        return await call_next(request)
    @app.get('/h4/harness.js')
    async def harness():return FileResponse(ROOT/'examples/linux_web/h4/harness.js',media_type='text/javascript')
    @app.get('/h4/config')
    async def settings():
        selected=read_selection(c)
        return {'method':method,'pilot':c['pilot'],'main':c['main'],'images':[{'id':r['id'],'url':'/h4/image/'+str(i)} for i,r in enumerate(selected)]}
    @app.get('/h4/image/{index}')
    async def image(index:int):return FileResponse(read_selection(c)[index]['image_path'])
    @app.get('/h4/clock')
    async def clock():return {'server_ms':time.perf_counter()*1000}
    @app.post('/h4/begin')
    async def begin(request:Request):
        value=await request.json();rt.events.trial=value['trial'];rt.styles.clear();rt.applied.clear();rt.row_sequence.clear()
        if value.get('phase')=='main':
            from .analysis import require_freeze
            require_freeze(c)
        rt.events.emit('trial_begin',**value);return {'ok':True}
    @app.post('/h4/events')
    async def browser_events(request:Request):
        values=await request.json()
        for value in values:rt.events.emit('browser',**value)
        return {'ok':True}
    @app.post('/h4/end')
    async def end(request:Request):
        value=await request.json();rt.events.emit('trial_end',**value);rt.events.trial=None;return {'ok':True}
    original_lifespan=app.router.lifespan_context
    from contextlib import asynccontextmanager
    @asynccontextmanager
    async def lifespan(app):
        async with original_lifespan(app):
            try:yield
            finally:await rt.close()
    app.router.lifespan_context=lifespan
    return app


def read_selection(c):
    from .common import checked
    return checked(absolute(c['output'])/'selection.json')['rows']
