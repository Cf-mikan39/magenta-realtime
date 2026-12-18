#!/usr/bin/env python3
"""Offline SDK/journal scheduling diagnostic; sockets are explicitly blocked."""
import asyncio
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.h4.common import config,checked_parent,absolute,atomic,digest


async def main():
    import httpx
    c=config();r=checked_parent(c);folder=ROOT/'outputs/evaluation/h4_review_20261215_01/diagnostics/gemini_offline'
    folder.mkdir(parents=True,exist_ok=False)
    os.environ['GEMINI_API_KEY']='offline-placeholder-never-transmitted'
    network_attempts=[]
    def blocked(*args,**kwargs):network_attempts.append('blocked socket call');raise RuntimeError('Network disabled in offline diagnostic')
    socket.socket.connect=blocked;socket.socket.connect_ex=blocked
    rows=[];done=threading.Event();loop_thread=threading.get_ident();last=[time.perf_counter()]
    def sampler():
        while not done.wait(.025):
            now=time.perf_counter()
            if now-last[0]<.05:continue
            frame=sys._current_frames().get(loop_thread);stack=[]
            while frame and len(stack)<12:
                stack.append({'file':frame.f_code.co_filename,'function':frame.f_code.co_name,'line':frame.f_lineno});frame=frame.f_back
            rows.append({'event':'stack','t':now,'stale_ms':(now-last[0])*1000,'stack':stack})
    async def beat():
        while True:
            before=time.perf_counter();await asyncio.sleep(.01);last[0]=time.perf_counter()
            if last[0]-before>.02:rows.append({'event':'loop_lag','t':last[0],'elapsed_ms':(last[0]-before)*1000})
    thread=threading.Thread(target=sampler,daemon=True);thread.start();heartbeat=asyncio.create_task(beat());results=[]
    try:
        await asyncio.sleep(.03)
        from evaluation.h1.performance.gemini_queue import infer_once
        def handler(request):
            rows.append({'event':'mock_transport','t':time.perf_counter()})
            return httpx.Response(200,json={'candidates':[{'content':{'role':'model','parts':[{'text':'ambient, piano'}]},'finishReason':'STOP'}],
                 'modelVersion':'offline-mock','usageMetadata':{'promptTokenCount':1,'candidatesTokenCount':2,'totalTokenCount':3}})
        for i in range(3):
            t=time.perf_counter();rows.append({'event':'begin','index':i,'t':t})
            value=await infer_once(r['models']['methods']['V1'],b'offline-mock-not-an-image',dict(r['config']['vlm'],timeout_seconds=120),folder/(str(i)+'.json'),transport=httpx.MockTransport(handler))
            results.append({'index':i,'elapsed_ms':(time.perf_counter()-t)*1000,'raw':value['raw']});await asyncio.sleep(.03)
    finally:
        done.set();thread.join(2);heartbeat.cancel();await asyncio.gather(heartbeat,return_exceptions=True)
        atomic(folder/'diagnostic.json',{'kind':'offline SDK/journal only; not Gemini inference latency','network_attempts':network_attempts,'physical_api_requests':0,
               'results':results,'events':rows,'script_sha256':digest(__file__)})
    print(json.dumps({'output':str(folder),'results':results,'network_attempts':len(network_attempts)}))


if __name__=='__main__':asyncio.run(main())
