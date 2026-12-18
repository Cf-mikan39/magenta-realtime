"""Bounded memory-only trace; disk serialization runs after audio stops."""
import asyncio
from collections import deque
import gc
import json
from pathlib import Path
import sys
import threading
import time


class Probe:
    def __init__(self,settings,trial=lambda:None):
        self.settings=settings;self.enabled=settings['enabled'];self.trial=trial
        self.rows=deque(maxlen=settings['max_events']);self.overwritten=0
        self.lock=threading.Lock();self.stop_event=threading.Event()
        self.last_beat=time.perf_counter();self.thread=None;self.task=None;self.gc_starts={}

    def emit(self,event,**data):
        if not self.enabled:return
        row={'event':event,'t':time.perf_counter(),'trial':self.trial(),'thread':threading.get_ident(),**data}
        with self.lock:
            if len(self.rows)==self.rows.maxlen:self.overwritten+=1
            self.rows.append(row)

    def timed(self,name,fn,*args,**kwargs):
        self.emit(name+'_begin');t=time.perf_counter()
        try:return fn(*args,**kwargs)
        finally:self.emit(name+'_end',elapsed_ms=(time.perf_counter()-t)*1000)

    def start(self):
        if not self.enabled or self.task is not None:return
        self.loop_thread=threading.get_ident();self.last_beat=time.perf_counter()
        async def heartbeat():
            step=self.settings['heartbeat_seconds']
            while True:
                before=time.perf_counter();await asyncio.sleep(step)
                now=time.perf_counter();self.last_beat=now
                if now-before>2*step:self.emit('loop_lag',elapsed_ms=(now-before)*1000)
        def watchdog():
            threshold=self.settings['stack_threshold_seconds'];last=0.
            while not self.stop_event.wait(min(threshold/2,.025)):
                now=time.perf_counter()
                if now-self.last_beat<threshold or now-last<self.settings['stack_interval_seconds']:continue
                last=now;stacks=[]
                # Capture code locations only, never locals, arguments or keys.
                for ident,frame in sys._current_frames().items():
                    frames=[]
                    while frame and len(frames)<12:
                        frames.append({'file':frame.f_code.co_filename,'line':frame.f_lineno,'function':frame.f_code.co_name});frame=frame.f_back
                    stacks.append({'thread':ident,'event_loop':ident==self.loop_thread,'stack':frames})
                self.emit('loop_stall_stack',stale_ms=(now-self.last_beat)*1000,stacks=stacks)
        def collect(phase,info):
            key=(threading.get_ident(),info['generation'])
            if phase=='start':self.gc_starts[key]=time.perf_counter()
            else:self.emit('gc',generation=info['generation'],elapsed_ms=(time.perf_counter()-self.gc_starts.pop(key,time.perf_counter()))*1000,collected=info['collected'])
        self.collect=collect;gc.callbacks.append(collect)
        self.task=asyncio.create_task(heartbeat());self.thread=threading.Thread(target=watchdog,name='h4-final-watchdog',daemon=True);self.thread.start()

    async def stop(self):
        self.stop_event.set()
        if self.task:
            self.task.cancel();await asyncio.gather(self.task,return_exceptions=True)
            if self.collect in gc.callbacks:gc.callbacks.remove(self.collect)
        if self.thread:await asyncio.to_thread(self.thread.join,2)

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        # Never overwrite a previous diagnostic trace.
        with path.open('x') as f:
            f.write(json.dumps({'event':'trace_scope','enabled':self.enabled,'overwritten_events':self.overwritten,'max_events':self.rows.maxlen,'meaning':'Diagnostic hooks affect timing; not an uninstrumented replication'})+'\n')
            for row in self.rows:f.write(json.dumps(row,allow_nan=False)+'\n')
