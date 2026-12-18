#!/usr/bin/env python3
"""AGENTS28: separate, instrumented local diagnostic. Never a main score."""
import argparse
import asyncio
import contextlib
import gc
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.h4.common import config,absolute,atomic,digest


def settings(folder):
    c=config();return c|{'output':str(folder),'pilot':{'seconds':45,'interval_seconds':5,'repeats':1}}


def serve(folder,offload=False):
    import evaluation.h4.server as server
    import uvicorn
    base=server.Runtime
    class TraceRuntime(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.last_beat=time.perf_counter();self.done=threading.Event();self.beat=None
            if offload:
                import numpy as np
                from evaluation.h4.engine import STAGES
                async def raw_direct(data,sequence):
                    path=self.engine.folder/('input_'+str(sequence)+'.png');t=time.perf_counter()
                    await asyncio.to_thread(path.write_bytes,data)
                    self.events.emit('diag_offloaded_image_write',sequence=sequence,elapsed_ms=(time.perf_counter()-t)*1000)
                    result=await asyncio.to_thread(self.engine.direct.infer,path)
                    stats=STAGES.get()
                    if stats is not None:stats.update(result['stages'])
                    z=np.asarray(result['value'],np.float32)
                    if self.engine.m['space']=='musiccoca_text_raw':z=await asyncio.to_thread(self.engine.music.map_text_embeddings,z,seed=0,normalize=True)
                    return z
                self.engine.raw_direct=raw_direct
            self.loop_thread=threading.get_ident();self.gc_starts={}
            def collect(phase,info):
                key=(threading.get_ident(),info['generation'])
                if phase=='start':self.gc_starts[key]=time.perf_counter()
                else:self.events.emit('diag_gc',thread=key[0],generation=key[1],elapsed_ms=(time.perf_counter()-self.gc_starts.pop(key,time.perf_counter()))*1000,collected=info['collected'])
            self.collect=collect;gc.callbacks.append(collect)
            def sample():
                while not self.done.wait(.025):
                    now=time.perf_counter()
                    if self.beat is None or now-self.last_beat<.05:continue
                    frame=sys._current_frames().get(self.loop_thread);stack=[]
                    while frame and len(stack)<16:
                        stack.append({'file':frame.f_code.co_filename,'line':frame.f_lineno,'function':frame.f_code.co_name});frame=frame.f_back
                    self.events.emit('diag_loop_stack',stale_ms=(now-self.last_beat)*1000,stack=stack)
            self.sampler=threading.Thread(target=sample,daemon=True);self.sampler.start()
            async def beat():
                while True:
                    before=time.perf_counter();await asyncio.sleep(.01);now=time.perf_counter();self.last_beat=now
                    if now-before>.02:self.events.emit('diag_loop_lag',elapsed_ms=(now-before)*1000)
            self.beat_loop=beat
        def bindings(self,web):
            super().bindings(web);rt=self;ring=web.StereoRingBuffer
            class TraceRing(ring):
                def write(self,samples,timeout=None):
                    t=time.perf_counter();before=self.available;rt.events.emit('diag_write_begin',frame_id=rt.last_generated['frame_id'],available=before)
                    ok=super().write(samples,timeout)
                    rt.events.emit('diag_write_end',frame_id=rt.last_generated['frame_id'],success=ok,available=self.available,elapsed_ms=(time.perf_counter()-t)*1000);return ok
                def read(self,*args,**kwargs):
                    value=super().read(*args,**kwargs);rt.events.emit('diag_read',available=self.available,missing=value[1]);return value
            web.StereoRingBuffer=TraceRing;run=web._run_stream
            class Socket:
                def __init__(self,ws):self.ws=ws
                def __getattr__(self,k):return getattr(self.ws,k)
                async def send_bytes(self,data):
                    t=time.perf_counter();rt.events.emit('diag_send_begin')
                    try:return await self.ws.send_bytes(data)
                    finally:rt.events.emit('diag_send_end',elapsed_ms=(time.perf_counter()-t)*1000)
                async def send_json(self,data):
                    t=time.perf_counter()
                    try:return await self.ws.send_json(data)
                    finally:
                        if time.perf_counter()-t>.02:rt.events.emit('diag_json_slow',kind=data.get('type'),elapsed_ms=(time.perf_counter()-t)*1000)
            async def stream(**kwargs):
                if rt.beat is None:rt.beat=asyncio.create_task(rt.beat_loop())
                kwargs['websocket']=Socket(kwargs['websocket']);return await run(**kwargs)
            web._run_stream=stream
        async def close(self):
            self.done.set();self.sampler.join(2)
            if self.beat:
                self.beat.cancel();await asyncio.gather(self.beat,return_exceptions=True)
            gc.callbacks.remove(self.collect);await super().close()
    server.Runtime=TraceRuntime
    app=server.application(settings(folder),'D1',folder)
    uvicorn.run(app,host='127.0.0.1',port=8027)


def run(folder,offload=False):
    import httpx
    from evaluation.h4.orchestrate import wait_idle,browser_command
    wait_idle();folder.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,folder/'diagnostic_script.py')
    shutil.copyfile(absolute(config()['output'])/'selection.json',folder/'selection.json')
    c=settings(folder);record={'kind':'diagnostic_only','method':'D1','image_write_offloaded':offload,'config':c,'script_sha256':digest(__file__),'gemini_calls':0,'status':'running'}
    atomic(folder/'diagnostic.json',record)
    p=None
    try:
        with (folder/'launch.log').open('w') as log:
            command=[sys.executable,'-B',__file__,'--server','--output',str(folder)]
            if offload:command.append('--offload-image-write')
            p=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            start=time.monotonic()
            while True:
                if p.poll() is not None:raise RuntimeError('Diagnostic server stopped; inspect launch.log')
                try:
                    if httpx.get('http://127.0.0.1:8027/api/health',timeout=1).status_code==200:break
                except httpx.HTTPError:pass
                if time.monotonic()-start>300:raise TimeoutError('Diagnostic startup')
                time.sleep(.5)
            with (folder/'browser_driver.log').open('w') as blog:subprocess.run(browser_command(c,'pilot',folder),cwd=ROOT,stdout=blog,stderr=subprocess.STDOUT,check=True)
        record['status']='complete'
    except BaseException as exc:record.update(status='failed',exception_type=type(exc).__name__);raise
    finally:
        if p and p.poll() is None:
            p.send_signal(signal.SIGINT)
            try:p.wait(30)
            except subprocess.TimeoutExpired:p.terminate();p.wait(15)
        record['files']={str(p.relative_to(folder)):digest(p) for p in folder.rglob('*') if p.is_file() and p.name!='diagnostic.json'}
        atomic(folder/'diagnostic.json',record);wait_idle()
    print(json.dumps({'status':record['status'],'output':str(folder)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--server',action='store_true');p.add_argument('--output',type=Path,required=True);p.add_argument('--offload-image-write',action='store_true');a=p.parse_args()
    (serve if a.server else run)(a.output.resolve(),a.offload_image_write)
