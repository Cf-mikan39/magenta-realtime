#!/usr/bin/env python3
"""Bounded offline producer/FIFO/sender cases; no GPU models or API calls."""
import argparse
import asyncio
import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from evaluation.h4_final.probe import Probe
from evaluation.h4_final.review import historical_review
from evaluation.h4_final.protocol import spec
from evaluation.h4.common import atomic,digest


async def mock_case(name,folder,settings):
    from evaluation.h4.server import original_web
    from magenta_rt.realtime import StereoRingBuffer
    from magenta_rt.realtime_server import JaxRealtimeProducer,PromptSnapshot,MidiConditioning,DrumConditioning,SamplingConditioning,PerformanceConditioning
    web=original_web()  # Imports/initialization precede audio and heartbeat.
    probe=Probe(settings,lambda:'offline');probe.start();timeouts=[];sent=[]
    class Ring(StereoRingBuffer):
        def write(self,samples,timeout=None):
            t=time.perf_counter();before=self.available;ok=super().write(samples,timeout)
            probe.emit('fifo_write',available_before=before,available_after=self.available,success=ok,elapsed_ms=(time.perf_counter()-t)*1000)
            if not ok:timeouts.append(int(samples[0,0]))
            return ok
    class Model:
        def __init__(self):self.i=0
        def generate(self,**kwargs):
            time.sleep(.002);self.i+=1
            return SimpleNamespace(sample_rate=48000,num_channels=2,num_samples=1920,samples=np.full((1920,2),self.i,np.float32)),self.i
    class Finished(Exception):pass
    class Socket:
        async def send_bytes(self,data):
            if name=='slow_socket' and len(sent)==5:
                probe.emit('socket_wait_begin');await asyncio.sleep(.25);probe.emit('socket_wait_end')
            sent.append(int(np.frombuffer(data,dtype='<f4')[0]))
            if len(sent)>=30:raise Finished()
    async def disturb():
        await asyncio.sleep(.2)
        if name=='sync_image_save':probe.timed('mock_image_save',time.sleep,.25)
        elif name in ['thread_image_save','thread_ipc','mock_sdk_journal']:
            await asyncio.to_thread(probe.timed,name,time.sleep,.25)
    ring=Ring(3*1920);producer=JaxRealtimeProducer(mrt=Model(),prompt=SimpleNamespace(get=lambda:PromptSnapshot('mock',None,0)),ring_buffer=ring)
    producer.start();await asyncio.to_thread(ring.wait_for_available,3*1920,2)
    disturbance=asyncio.create_task(disturb())
    async def send_json(data):pass
    try:
        try:
            await web._send_audio(websocket=Socket(),send_lock=asyncio.Lock(),send_json=send_json,ring_buffer=ring,producer=producer,
                midi=MidiConditioning(),drums=DrumConditioning(),sampling=SamplingConditioning(),recorder=SimpleNamespace(write=lambda x:None,snapshot=lambda:SimpleNamespace(active=False,duration_seconds=0)),performance=PerformanceConditioning())
        except Finished:pass
        await disturbance
    finally:
        producer.stop();await asyncio.to_thread(producer.join,2);await probe.stop()
    probe.save(folder/(name+'.jsonl'))
    lag=[r['elapsed_ms'] for r in probe.rows if r['event']=='loop_lag']
    gaps=sorted(set(range(min(sent),max(sent)+1))-set(sent))
    return {'fifo_timeouts':len(timeouts),'sent_internal_gaps':gaps,'loop_lag_max_ms':max(lag,default=0),
        'stack_samples':sum(r['event']=='loop_stall_stack' for r in probe.rows),'frames_sent':len(sent),'overwritten_events':probe.overwritten,
        'scope':'Mock waveform; real original producer/FIFO/sender, no neural model or real Worklet'}


async def mocks(folder,settings):
    results={}
    for name in ['baseline','sync_image_save','thread_image_save','thread_ipc','mock_sdk_journal','slow_socket']:
        results[name]=await mock_case(name,folder,settings)
    cost=[]
    for _ in range(3):
        probe=Probe(settings);t=time.perf_counter()
        for i in range(10000):probe.emit('benchmark',frame_id=i)
        cost.append((time.perf_counter()-t)*1e6/10000)
    return {'cases':results,'probe_emit_us_per_call_median':statistics.median(cost),
        'overhead_limit':'Memory event append microbenchmark only; not full GPU/browser overhead or a no-drop guarantee'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    historical_review(a.output/'historical')
    # A new offline-only directory; no experiment --execute or API options.
    from unittest.mock import patch
    with patch('socket.socket.connect',side_effect=AssertionError('External sockets prohibited')):
        result=asyncio.run(mocks(a.output,spec()['diagnostics']))
    result.update({'new_api_requests':0,'real_model_inference':False,'script_sha256':digest(__file__)})
    atomic(a.output/'mock_summary.json',result);print(json.dumps(result,ensure_ascii=False))
