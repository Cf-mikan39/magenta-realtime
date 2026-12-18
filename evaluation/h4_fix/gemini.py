"""Dedicated I/O thread, unchanged H1 single-request payload, durable cap."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextlib
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import threading
import uuid
from evaluation.h4.common import atomic,read,digest


def retry_after(value,now=None):
    if not value:return 0.
    try:result=float(value)
    except (ValueError,TypeError):
        try:result=parsedate_to_datetime(value).timestamp()-(time.time() if now is None else now)
        except (ValueError,TypeError,OverflowError):return 0.
    import math
    return max(0.,result) if math.isfinite(result) else 0.


class GeminiIO:
    def __init__(self,root,parent_count,parent_state_sha,cap,retry,model,settings,events,
                 *,infer=None,transport_factory=None,sleep=time.sleep,wall=time.time):
        self.root=Path(root);self.parent_count=parent_count;self.parent_sha=parent_state_sha
        self.cap=cap;self.retry=retry;self.model=model;self.settings=settings;self.events=events
        self.infer=infer;self.transport_factory=transport_factory;self.sleep=sleep;self.wall=wall
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='h4-gemini-io')
        self.async_lock=asyncio.Lock()
    def prepare(self):
        # Called before audio starts. Keep per-physical-request client lifecycle
        # of frozen infer_once; no shared SDK client or hidden retry semantics.
        if self.infer is None:
            from evaluation.h1.performance.gemini_queue import infer_once
            from google import genai
            from google.genai import types
            self.infer=infer_once
        import httpx
    def _state(self):
        p=self.root/'state.json'
        s=read(p) if p.exists() else {'physical_requests':0,'not_before':0,'pending':None,'parent_count':self.parent_count,'parent_state_sha256':self.parent_sha}
        if s['parent_count']!=self.parent_count or s['parent_state_sha256']!=self.parent_sha:raise ValueError('Gemini history link changed')
        return s
    @contextlib.contextmanager
    def locked(self):
        self.root.mkdir(parents=True,exist_ok=True)
        with (self.root/'.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX);yield
    def reserve(self,image_sha):
        with self.locked():
            s=self._state()
            if s['pending']:raise RuntimeError('Unknown Gemini completion: '+s['pending']['request_id']+'; explicit --retry-interrupted-request required')
            if self.parent_count+s['physical_requests']>=self.cap:raise RuntimeError('Gemini cumulative request cap reached')
            wait=max(0,s['not_before']-self.wall())
            if wait:return None,wait
            s['physical_requests']+=1
            req={'request_id':uuid.uuid4().hex,'number':s['physical_requests'],'image_sha256':image_sha,'reserved_unix':self.wall(),'status':'reserved_unknown_completion',
                 'authorized_cumulative_cap':self.cap,'cumulative_reserved':self.parent_count+s['physical_requests']}
            s['pending']=req;atomic(self.root/'state.json',s);atomic(self.root/'reservations'/(req['request_id']+'.json'),req)
            return req,0.
    def finish(self,req,status,delay,attempt_path):
        with self.locked():
            s=self._state()
            if not s['pending'] or s['pending']['request_id']!=req['request_id']:raise RuntimeError('Gemini pending request mismatch')
            atomic(self.root/'reservations'/(req['request_id']+'.json'),req|{'status':status,'attempt_sha256':digest(attempt_path),'finished_unix':self.wall()})
            s['pending']=None;s['not_before']=self.wall()+delay;atomic(self.root/'state.json',s)
    def authorize_unknown(self,request_id):
        with self.locked():
            s=self._state();p=s['pending']
            if not p or p['request_id']!=request_id:raise ValueError('Interrupted request ID is not pending')
            # Completed journal can settle a crash between journal and state.
            path=self.root/'attempts'/(str(p['number']).zfill(8)+'.json')
            settled=read(path)['attempts'][-1]['status'] if path.exists() else 'unknown'
            atomic(self.root/'recoveries'/(request_id+'.json'),{'request_id':request_id,'request':p,'explicit_authorization':True,
                'prior_completion':settled,'possible_duplicate_billing':settled=='unknown','counter_preserved':s['physical_requests']})
            record=p|{'status':settled if settled in ['complete','failed'] else 'abandoned_unknown','explicit_recovery':request_id}
            if path.exists():record['attempt_sha256']=digest(path)
            atomic(self.root/'reservations'/(request_id+'.json'),record)
            s['pending']=None;atomic(self.root/'state.json',s)
    def _call(self,jpeg,cancel=None):
        import httpx
        attempts=0;waited=0.;image_sha=hashlib.sha256(jpeg).hexdigest()
        while True:
            if cancel and cancel.is_set():raise RuntimeError('Gemini session cancelled before another physical request')
            req,wait=self.reserve(image_sha)
            if wait:
                if waited+wait>self.retry['max_wait_seconds_per_image']:raise RuntimeError('Gemini persisted backoff exceeds image wait budget; retained for resume')
                self.events.emit('gemini_pacing_wait',seconds=wait)
                if cancel and self.sleep is time.sleep:
                    if cancel.wait(wait):raise RuntimeError('Gemini session cancelled during backoff')
                else:self.sleep(wait)
                waited+=wait;continue
            attempts+=1;path=self.root/'attempts'/(str(req['number']).zfill(8)+'.json');headers={}
            t=time.perf_counter()
            base=self.transport_factory() if self.transport_factory else httpx.AsyncHTTPTransport(retries=0)
            class Observed(httpx.AsyncBaseTransport):
                async def handle_async_request(self,request):
                    response=await base.handle_async_request(request)
                    headers['status']=response.status_code;headers['retry_after']=retry_after(response.headers.get('retry-after'))
                    return response
                async def aclose(self):await base.aclose()
            try:
                result=asyncio.run(self.infer(self.model,jpeg,self.settings,path,transport=Observed()))
            except Exception:
                # A journal is proof that frozen infer_once completed its own
                # audit. Without it keep the reservation unknown and stop.
                if not path.exists():raise RuntimeError('Gemini attempt audit missing; request remains pending') from None
                entry=read(path)['attempts'][-1];transient=entry.get('retryable_transport',False)
                delay=max(self.settings['h4_interval_seconds'],headers.get('retry_after',0),
                    min(self.retry['max_backoff_seconds'],self.retry['base_backoff_seconds']*2**(attempts-1))) if transient else self.settings['h4_interval_seconds']
                self.finish(req,'failed',delay,path)
                self.events.emit('gemini_attempt_failed',request_id=req['request_id'],http_status=entry.get('http_status'),retry_after_seconds=headers.get('retry_after',0),backoff_seconds=delay)
                if not transient or attempts>=self.retry['max_attempts_per_image']:raise RuntimeError('Gemini attempt failed; see sanitized journal') from None
                continue
            elapsed=(time.perf_counter()-t)*1000
            self.finish(req,'complete',self.settings['h4_interval_seconds'],path)
            self.events.emit('vlm_response',method='V1',raw=result['raw'],inference_ms=elapsed,fresh_inference=True,physical_request_id=req['request_id'])
            return result['raw']
    async def infer_async(self,jpeg):
        if not os.environ.get('GEMINI_API_KEY'):raise ValueError('GEMINI_API_KEY missing')
        async with self.async_lock:
            loop=asyncio.get_running_loop();cancel=threading.Event()
            future=loop.run_in_executor(self.executor,self._call,jpeg,cancel)
            try:return await asyncio.shield(future)
            except asyncio.CancelledError:
                cancel.set()
                # Settle the already sent attempt, suppress future retries, and
                # avoid leaving queued requests after a session disappears.
                while not future.done():
                    try:await asyncio.shield(future)
                    except asyncio.CancelledError:continue
                    except Exception:break
                if not future.cancelled():future.exception()
                raise
    async def close(self):await asyncio.to_thread(self.executor.shutdown,wait=True)
