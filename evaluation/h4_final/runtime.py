"""Lifecycle correction plus observational hooks; no scheduler/ML changes."""
import asyncio
import hashlib
from pathlib import Path
import time
import numpy as np
from evaluation.h4 import server
from evaluation.h4.common import manifest as original_manifest
from evaluation.h4.engine import STAGES
from evaluation.h4_fix.runtime import FixedEngine,drain_on_cancel,install as base_install
from .probe import Probe

BASE_RUNTIME=server.Runtime
BASE_APPLICATION=server.application
BASE_OVERLAY=server.overlay_app_js


def overlay_app_js(text):
    text=BASE_OVERLAY(text)
    marker='playerNode.port.onmessage = ({ data }) => {'
    if text.count(marker)!=1:raise ValueError('Player callback changed')
    text=text.replace(marker,"""const h4Observer = createPlayerObserver({context: audioContext, node: playerNode,
    currentContext: () => audioContext, currentNode: () => playerNode, stopping: () => stopping,
    played: (data, ctx) => window.__h4Played?.(data, ctx),
    retired: (data, reason) => window.__h4Retired?.(data, reason)});
  playerNode.port.onmessage = ({ data }) => {""")
    old="if(data.type==='h4_played'){ window.__h4Played?.(data,audioContext); return; }"
    if text.count(old)!=1:raise ValueError('H4 notification forwarding changed')
    text=text.replace(old,'if (h4Observer(data)) return;')
    old='} else if (data instanceof ArrayBuffer && playerNode) {'
    if text.count(old)!=1:raise ValueError('Browser audio receive route changed')
    text=text.replace(old,old+'\n        window.__h4Received?.(data, window.__h4NextFrame);')
    return "import {createPlayerObserver} from '/h4/player-lifecycle.js';\n"+text


def overlay_harness(text):
    marker='window.__h4Played=(data,ctx)=>{'
    if text.count(marker)!=1:raise ValueError('H4 harness changed')
    return text.replace(marker,"window.__h4Retired=(data,reason)=>emit('retired_player_notification',{reason,frame:data.frame});\n  window.__h4Received=(data,frame)=>emit('audio_received',{frame,bytes:data.byteLength});\n  "+marker)


class TraceEngine(FixedEngine):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.probe=Probe(self.c['io_fix']['diagnostics'],lambda:self.events.trial)
        if self.gemini_io:
            q=self.gemini_io
            for name in ['reserve','finish']:
                original=getattr(q,name)
                def observed(*a,_fn=original,_name=name,**kw):return self.probe.timed('gemini_'+_name,_fn,*a,**kw)
                setattr(q,name,observed)
            infer=q.infer
            async def adapter(*a,**kw):
                self.probe.emit('gemini_adapter_begin');t=time.perf_counter()
                try:return await infer(*a,**kw)
                finally:self.probe.emit('gemini_adapter_end',elapsed_ms=(time.perf_counter()-t)*1000)
            q.infer=adapter
    async def raw_direct(self,data,sequence):
        async def work():
            path=self.folder/('input_'+str(sequence)+'.png');p=self.probe
            def phase(name,fn,*a,**kw):
                p.emit(name+'_begin',sequence=sequence);t=time.perf_counter()
                try:return fn(*a,**kw)
                finally:p.emit(name+'_end',sequence=sequence,elapsed_ms=(time.perf_counter()-t)*1000)
            p.emit('image_save_queued',sequence=sequence,image_sha256=hashlib.sha256(data).hexdigest())
            await asyncio.to_thread(phase,'image_save',path.write_bytes,data)
            result=await asyncio.to_thread(phase,'direct_ipc',self.direct.infer,path)
            p.emit('worker_stage_durations',sequence=sequence,stages=result['stages'])
            stats=STAGES.get()
            if stats is not None:stats.update(result['stages'])
            z=np.asarray(result['value'],np.float32)
            if self.m['space']=='musiccoca_text_raw':z=await asyncio.to_thread(phase,'text_mapper',self.music.map_text_embeddings,z,seed=0,normalize=True)
            return z
        async with self.direct_lock:return await drain_on_cancel(asyncio.create_task(work()))


def install(c):
    from .protocol import source_pins
    base_install(c);server.Engine=TraceEngine;created={}
    def manifest(config,folder,extra=None):return original_manifest(config,folder,dict(extra or {},sources=source_pins()))
    server.manifest=manifest;server.overlay_app_js=overlay_app_js
    class Runtime(BASE_RUNTIME):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.probe=self.engine.probe if self.engine else Probe(c['io_fix']['diagnostics'],lambda:self.events.trial)
            created[str(self.folder)]=self
        def bindings(self,web):
            super().bindings(web);rt=self;p=self.probe;base_ring=web.StereoRingBuffer;base_producer=web.JaxRealtimeProducer
            class Ring(base_ring):
                def write(self,samples,timeout=None):
                    fid=rt.last_generated['frame_id'];p.emit('fifo_write_begin',frame_id=fid,available=self.available,capacity=self.capacity,timeout=timeout);t=time.perf_counter()
                    try:
                        ok=super().write(samples,timeout)
                        p.emit('fifo_write_end',frame_id=fid,success=ok,available=self.available,elapsed_ms=(time.perf_counter()-t)*1000);return ok
                    except Exception as exc:p.emit('fifo_write_error',frame_id=fid,exception_type=type(exc).__name__);raise
                def read(self,*args,**kwargs):
                    value=super().read(*args,**kwargs);p.emit('fifo_read',available=self.available,missing=value[1],frame_id=self.last_read.get('frame_id') if self.last_read else None);return value
            class Model:
                def __init__(self,mrt):self.mrt=mrt
                def __getattr__(self,key):return getattr(self.mrt,key)
                def generate(self,**kw):
                    p.emit('generate_begin',frame_id=rt.frame_counter,state_reset=kw.get('state') is None)
                    try:return self.mrt.generate(**kw)
                    finally:p.emit('generate_end',frame_id=rt.frame_counter)
            class Producer(base_producer):
                def __init__(self,**kw):kw['mrt']=Model(kw['mrt']);super().__init__(**kw)
            run=web._run_stream
            class Socket:
                def __init__(self,ws):self.ws=ws
                def __getattr__(self,k):return getattr(self.ws,k)
                async def send_bytes(self,data):
                    p.emit('ws_pcm_begin',frame_id=rt.ring.last_read.get('frame_id') if rt.ring and rt.ring.last_read else None);t=time.perf_counter()
                    try:return await self.ws.send_bytes(data)
                    finally:p.emit('ws_pcm_end',elapsed_ms=(time.perf_counter()-t)*1000)
                async def send_json(self,data):
                    p.emit('ws_json_begin',kind=data.get('type'));t=time.perf_counter()
                    try:return await self.ws.send_json(data)
                    finally:p.emit('ws_json_end',kind=data.get('type'),elapsed_ms=(time.perf_counter()-t)*1000)
            async def stream(**kw):
                p.start();kw['websocket']=Socket(kw['websocket']);return await run(**kw)
            web.StereoRingBuffer=Ring;web.JaxRealtimeProducer=Producer;web._run_stream=stream
        async def close(self):
            try:await super().close()
            finally:
                await self.probe.stop()
                await asyncio.to_thread(self.probe.save,self.folder/'diagnostic_events.jsonl')
    server.Runtime=Runtime
    def application(config,method,folder,**kwargs):
        from fastapi.responses import Response,FileResponse
        app=BASE_APPLICATION(config,method,folder,**kwargs);rt=created.pop(str(Path(folder)));app.state.h4_diagnostics=rt
        @app.middleware('http')
        async def diagnostics(request,call_next):
            path=request.url.path
            if path=='/h4/player-lifecycle.js':return FileResponse(Path(__file__).with_name('player_lifecycle.js'),media_type='text/javascript')
            if path=='/h4/harness.js':return Response(overlay_harness((server.ROOT/'examples/linux_web/h4/harness.js').read_text()),media_type='text/javascript')
            if path.startswith('/api/visual/frame/'):
                p=rt.probe;sequence=request.query_params.get('sequence');p.emit('image_post_begin',sequence=sequence);t=time.perf_counter()
                try:return await call_next(request)
                finally:p.emit('image_post_end',sequence=sequence,elapsed_ms=(time.perf_counter()-t)*1000)
            return await call_next(request)
        return app
    server.application=application
