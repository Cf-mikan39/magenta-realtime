"""Real adapter with MockTransport; no GPU inference or external sockets."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from evaluation.h4.engine import Engine,STAGES
from evaluation.h4_fix.runtime import FixedEngine
from evaluation.h4_fix.gemini import GeminiIO,retry_after
from evaluation.h4.common import config,checked_parent,atomic,read


class Log:
    def __init__(self):self.rows=[]
    def emit(self,event,**data):self.rows.append({'event':event,**data})


class IOFixTests(unittest.TestCase):
    def direct(self,folder,method='D1'):
        e=FixedEngine.__new__(FixedEngine);e.folder=Path(folder);e.direct_lock=asyncio.Lock();e.m={'space':'musiccoca_audio' if method in ['D1','D2'] else 'musiccoca_text_raw'}
        e.direct=SimpleNamespace(infer=lambda p:{'value':[1.,2.,3.],'stages':{'projection_ms':1}})
        e.music=SimpleNamespace(map_text_embeddings=lambda z,**kw:z*2);return e

    def test_direct_all_methods_same_bytes_path_and_output_as_original(self):
        async def run():
            with tempfile.TemporaryDirectory() as folder:
                for m in ['D1','D2','D3','D4']:
                    e=self.direct(folder,m);old=Engine.__new__(Engine);old.folder=e.folder;old.m=e.m;old.direct=e.direct;old.music=e.music
                    a=await Engine.raw_direct(old,b'unchanged-image-bytes',7);b=await e.raw_direct(b'unchanged-image-bytes',7)
                    np.testing.assert_array_equal(a,b);self.assertEqual((Path(folder)/'input_7.png').read_bytes(),b'unchanged-image-bytes')
        asyncio.run(run())

    def test_blocked_image_write_does_not_block_heartbeat_or_infer_early(self):
        async def run():
            with tempfile.TemporaryDirectory() as folder:
                e=self.direct(folder);entered=threading.Event();release=threading.Event();seen=[];write=Path.write_bytes
                def slow(path,data):entered.set();release.wait(2);return write(path,data)
                e.direct.infer=lambda p:seen.append(p.read_bytes()) or {'value':[1,2,3],'stages':{}}
                with patch.object(Path,'write_bytes',slow):
                    t=asyncio.create_task(e.raw_direct(b'one',1))
                    for _ in range(100):
                        if entered.is_set():break
                        await asyncio.sleep(.001)
                    ticks=0
                    for _ in range(10):await asyncio.sleep(.002);ticks+=1
                    self.assertEqual(seen,[]);self.assertEqual(ticks,10);release.set();await t
                self.assertEqual(seen,[b'one'])
        asyncio.run(run())

    def test_cancellation_drains_before_same_filename_reuse(self):
        async def run():
            with tempfile.TemporaryDirectory() as folder:
                e=self.direct(folder);entered=threading.Event();release=threading.Event();seen=[]
                def infer(p):
                    seen.append(p.read_bytes())
                    if len(seen)==1:entered.set();release.wait(2)
                    return {'value':[1,2,3],'stages':{}}
                e.direct.infer=infer;t=asyncio.create_task(e.raw_direct(b'first',1))
                while not entered.is_set():await asyncio.sleep(.001)
                t.cancel();second=asyncio.create_task(e.raw_direct(b'second',1));await asyncio.sleep(.02)
                self.assertEqual((Path(folder)/'input_1.png').read_bytes(),b'first');release.set()
                with self.assertRaises(asyncio.CancelledError):await t
                await second;self.assertEqual(seen,[b'first',b'second'])
        asyncio.run(run())

    def test_write_failure_never_calls_predictor(self):
        async def run():
            with tempfile.TemporaryDirectory() as folder:
                e=self.direct(folder);e.direct.infer=lambda p:self.fail('Worker called after failed save')
                with patch.object(Path,'write_bytes',side_effect=OSError('simulated failure')):
                    with self.assertRaises(OSError):await e.raw_direct(b'x',1)
        asyncio.run(run())

    def queue(self,folder,cap=84,**kwargs):
        r=checked_parent(config());settings=dict(r['config']['vlm'],timeout_seconds=2,h4_interval_seconds=.001)
        retry={'max_attempts_per_image':3,'base_backoff_seconds':.001,'max_backoff_seconds':1,'max_wait_seconds_per_image':10}
        return GeminiIO(folder,81,'fixed-parent-hash',cap,retry,r['models']['methods']['V1'],settings,Log(),**kwargs)

    def test_actual_sdk_payload_matches_original_and_cap_persists(self):
        import httpx
        from evaluation.h1.performance.gemini_queue import infer_once
        async def run():
            with tempfile.TemporaryDirectory() as folder:
                payload=[]
                def handler(request):
                    payload.append(json.loads(request.content));return httpx.Response(200,json={'candidates':[{'content':{'parts':[{'text':'ambient, piano'}]},'finishReason':'STOP'}],'modelVersion':'offline-mock'})
                q=self.queue(Path(folder)/'queue',cap=82,transport_factory=lambda:httpx.MockTransport(handler));q.prepare()
                try:
                    await infer_once(q.model,b'fixed-image',q.settings,Path(folder)/'old.json',transport=httpx.MockTransport(handler))
                    self.assertEqual(await q.infer_async(b'fixed-image'),'ambient, piano')
                    self.assertEqual(payload[0],payload[1]);self.assertEqual(len(payload),2)
                finally:await q.close()
                resumed=self.queue(Path(folder)/'queue',cap=82,transport_factory=lambda:httpx.MockTransport(handler));resumed.prepare()
                try:
                    with self.assertRaisesRegex(RuntimeError,'cap'):await resumed.infer_async(b'fixed-image')
                    self.assertEqual(read(Path(folder)/'queue/state.json')['physical_requests'],1)
                finally:await resumed.close()
        with patch.dict(os.environ,{'GEMINI_API_KEY':'offline-placeholder'}),patch('socket.socket.connect',side_effect=AssertionError('External sockets prohibited')):asyncio.run(run())

    def test_retry_after_and_each_physical_attempt_journal(self):
        import httpx
        async def run():
            with tempfile.TemporaryDirectory() as folder:
                count=[0];clock=[100.]
                def handler(request):
                    count[0]+=1
                    if count[0]==1:return httpx.Response(429,headers={'Retry-After':'2'},json={'error':{'code':429,'message':'offline quota mock','status':'RESOURCE_EXHAUSTED'}})
                    return httpx.Response(200,json={'candidates':[{'content':{'parts':[{'text':'calm'}]},'finishReason':'STOP'}]})
                q=self.queue(folder,transport_factory=lambda:httpx.MockTransport(handler),wall=lambda:clock[0],sleep=lambda n:clock.__setitem__(0,clock[0]+n));q.prepare()
                try:
                    self.assertEqual(await q.infer_async(b'x'),'calm');self.assertEqual(count[0],2)
                    self.assertGreaterEqual(clock[0],102.);self.assertEqual(read(Path(folder)/'state.json')['physical_requests'],2)
                    self.assertEqual(read(Path(folder)/'attempts/00000001.json')['attempts'][0]['http_status'],429)
                    self.assertEqual(read(Path(folder)/'attempts/00000002.json')['attempts'][0]['status'],'complete')
                finally:await q.close()
        with patch.dict(os.environ,{'GEMINI_API_KEY':'offline-placeholder'}),patch('socket.socket.connect',side_effect=AssertionError('External sockets prohibited')):asyncio.run(run())

    def test_unknown_request_requires_exact_explicit_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            q=self.queue(folder)
            try:
                req,_=q.reserve('abc')
                with self.assertRaisesRegex(RuntimeError,'Unknown'):q.reserve('abc')
                with self.assertRaises(ValueError):q.authorize_unknown('wrong-id')
                q.authorize_unknown(req['request_id']);self.assertEqual(read(Path(folder)/'state.json')['physical_requests'],1)
                next_req,_=q.reserve('abc');self.assertEqual(next_req['number'],2)
            finally:q.executor.shutdown()

    def test_blocked_audit_and_api_wait_do_not_block_audio_like_loop(self):
        async def run():
            with tempfile.TemporaryDirectory() as folder:
                entered=threading.Event();release=threading.Event()
                async def infer(model,jpeg,settings,path,**kwargs):
                    entered.set();release.wait(2);await asyncio.sleep(.01)
                    atomic(path,{'attempts':[{'status':'complete'}]});return {'raw':'calm'}
                q=self.queue(folder,infer=infer)
                try:
                    t=asyncio.create_task(q.infer_async(b'x'))
                    while not entered.is_set():await asyncio.sleep(.001)
                    for _ in range(10):await asyncio.sleep(.002)
                    self.assertFalse(t.done());release.set();self.assertEqual(await t,'calm')
                finally:await q.close()
        with patch.dict(os.environ,{'GEMINI_API_KEY':'offline-placeholder'}):asyncio.run(run())

    def test_retry_after_http_date(self):
        self.assertEqual(retry_after('Thu, 01 Jan 1970 00:00:03 GMT',now=1),2.)
        self.assertEqual(retry_after('not a date'),0.);self.assertEqual(retry_after('nan'),0.)

    def test_cancelled_gemini_settles_one_attempt_without_retrying(self):
        async def run():
            with tempfile.TemporaryDirectory() as folder:
                entered=threading.Event();release=threading.Event();calls=[]
                async def infer(model,jpeg,settings,path,**kwargs):
                    calls.append(1);entered.set();release.wait(2)
                    atomic(path,{'attempts':[{'status':'failed','http_status':503,'retryable_transport':True}]})
                    raise RuntimeError('offline unavailable')
                q=self.queue(folder,infer=infer)
                try:
                    t=asyncio.create_task(q.infer_async(b'x'))
                    while not entered.is_set():await asyncio.sleep(.001)
                    t.cancel();release.set()
                    with self.assertRaises(asyncio.CancelledError):await t
                    self.assertEqual(len(calls),1);s=read(Path(folder)/'state.json')
                    self.assertEqual(s['physical_requests'],1);self.assertIsNone(s['pending'])
                finally:await q.close()
        with patch.dict(os.environ,{'GEMINI_API_KEY':'offline-placeholder'}):asyncio.run(run())

    def test_original_sender_and_fifo_continue_during_blocked_mock_api(self):
        async def run():
            from magenta_rt.realtime import StereoRingBuffer
            from magenta_rt.realtime_server import JaxRealtimeProducer,PromptSnapshot,MidiConditioning,DrumConditioning,SamplingConditioning,PerformanceConditioning
            from evaluation.h4.server import original_web
            web=original_web()  # Module setup is before audio, as in the server.
            class Ring(StereoRingBuffer):
                def __init__(self):super().__init__(5760);self.timeouts=0
                def write(self,samples,timeout=None):
                    ok=super().write(samples,timeout);self.timeouts+=not ok;return ok
            class Model:
                def __init__(self):self.i=0
                def generate(self,**kwargs):
                    self.i+=1;time.sleep(.001)
                    return SimpleNamespace(sample_rate=48000,num_channels=2,num_samples=1920,samples=np.full((1920,2),self.i,dtype=np.float32)),self.i
            class Finished(Exception):pass
            ids=[]
            class Socket:
                async def send_bytes(self,data):
                    ids.append(int(np.frombuffer(data,dtype='<f4')[0]))
                    if len(ids)==10:raise Finished()
            with tempfile.TemporaryDirectory() as folder:
                async def infer(model,jpeg,settings,path,**kwargs):
                    time.sleep(.25);atomic(path,{'attempts':[{'status':'complete'}]});return {'raw':'calm'}
                q=self.queue(folder,infer=infer);ring=Ring();p=JaxRealtimeProducer(mrt=Model(),prompt=SimpleNamespace(get=lambda:PromptSnapshot('test',None,0)),ring_buffer=ring);p.start()
                try:
                    await asyncio.to_thread(ring.wait_for_available,5760,1)
                    api=asyncio.create_task(q.infer_async(b'x'))
                    with self.assertRaises(Finished):
                        await web._send_audio(websocket=Socket(),send_lock=asyncio.Lock(),send_json=None,ring_buffer=ring,producer=p,
                            midi=MidiConditioning(),drums=DrumConditioning(),sampling=SamplingConditioning(),recorder=SimpleNamespace(write=lambda x:None),performance=PerformanceConditioning())
                    self.assertEqual(await api,'calm');self.assertEqual(ids,list(range(1,11)));self.assertEqual(ring.timeouts,0)
                finally:p.stop();await asyncio.to_thread(p.join,2);await q.close()
        with patch.dict(os.environ,{'GEMINI_API_KEY':'offline-placeholder'}):asyncio.run(run())

    def test_runner_reuses_case_and_builds_fixed_gemini_child_command(self):
        from evaluation.h4_fix import runner,protocol
        import evaluation.h4.orchestrate as old
        with tempfile.TemporaryDirectory() as folder:
            s=protocol.spec()|{'output':folder};seen=[];cases=[]
            class Child:
                def poll(self):return 0
            def launch(command,**kwargs):seen.append(command);return Child()
            def case(c,m,phase,attempt=None):
                old.subprocess.Popen(['python','-B','scripts/h4_realtime_benchmark.py','--server','--execute','--method',m,'--phase','main','--output',folder+'/C/main_'+m])
                v={'method':m,'status':'complete','folder':folder+'/C/main_'+m};cases.append(v);return v
            with patch.object(runner,'require_freeze'),patch.object(runner,'inventory',side_effect=lambda s:list(cases)),patch.object(runner,'plan',return_value={'remaining_physical_budget':69,'gemini_planned_without_retries':48}),patch('evaluation.h4_fix.runtime.install'),patch.object(old,'case',side_effect=case),patch('subprocess.Popen',side_effect=launch),patch.dict(os.environ,{'GEMINI_API_KEY':'offline-placeholder'}):
                result=runner.run(s,['V1'],Path(folder)/'config.json',allow_gemini=True,cap=150)
                self.assertEqual(result['status'],'complete');self.assertEqual(len(seen),1)
                cmd=seen[0];self.assertIn('scripts/fixed_h4_realtime_benchmark.py',cmd);self.assertIn('--allow-gemini',cmd)
                self.assertEqual(cmd[cmd.index('--max-gemini-requests')+1],'150');self.assertIn('--config',cmd)
                runner.run(s,['V1'],Path(folder)/'config.json',allow_gemini=True,cap=150)
                self.assertEqual(len(seen),1)

    def test_runner_launches_server_and_browser_through_original_case(self):
        from evaluation.h4_fix import runner,protocol
        import evaluation.h4.orchestrate as old
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            s=protocol.spec()|{'output':folder};seen=[];processes=[];original=old.subprocess
            class Child:
                def __init__(self,server):
                    self.pid=10000+len(processes);self.returncode=None if server else 0
                def poll(self):return self.returncode
                def send_signal(self,sig):self.returncode=0
                def wait(self,timeout=None):return self.returncode
            def launch(command,**kwargs):
                # Exercise real case()'s subprocess.STDOUT access for both children.
                self.assertEqual(kwargs['stderr'],subprocess.STDOUT)
                self.assertTrue(kwargs['start_new_session'])
                self.assertFalse(kwargs['stdout'].closed)
                self.assertIs(old.subprocess.PIPE,subprocess.PIPE)
                self.assertIs(old.subprocess.TimeoutExpired,subprocess.TimeoutExpired)
                child=Child('--server' in command);seen.append(command);processes.append(child)
                return child
            methods=['D1','D2','D3','D4','V1']
            with patch.object(runner,'require_freeze'),patch.object(runner,'plan',return_value={'remaining_physical_budget':69,'gemini_planned_without_retries':48}),patch('evaluation.h4_fix.runtime.install'),patch.object(old,'wait_idle'),patch.object(old,'Monitor'),patch.object(old,'checked_parent',return_value={'config':{'python':{'mrt2':'offline-python'}}}),patch.object(old,'python_path',side_effect=lambda p:p),patch.object(old.httpx,'get',return_value=SimpleNamespace(status_code=200)),patch('subprocess.Popen',side_effect=launch),patch.dict(os.environ,{'GEMINI_API_KEY':'offline-placeholder'}):
                result=runner.run(s,methods,Path(folder)/'config.json',allow_gemini=True,cap=150)
                self.assertEqual(result['status'],'complete')
                self.assertEqual(len(seen),10)
                self.assertTrue(all(v['status']=='complete' for v in runner.inventory(s)))
                runner.run(s,methods,Path(folder)/'config.json',allow_gemini=True,cap=150)
                self.assertEqual(len(seen),10)  # Saved cases reused, not relaunched.
            self.assertIs(old.subprocess,original)
            self.assertTrue(all(p.returncode==0 for p in processes))
            for server,browser in zip(seen[::2],seen[1::2]):
                self.assertIn('scripts/fixed_h4_realtime_benchmark.py',server)
                self.assertIn('--config',server)
                self.assertIn('evaluation.h4.browser',browser)
                if server[server.index('--method')+1]=='V1':
                    self.assertIn('--allow-gemini',server)
                    self.assertEqual(server[server.index('--max-gemini-requests')+1],'150')

    def test_application_initializes_with_single_signed_manifest(self):
        from contextlib import ExitStack
        from unittest.mock import Mock
        import httpx
        import magenta_rt
        from evaluation.h4 import common,server
        from evaluation.h4_fix import protocol,runtime
        real_digest=common.digest
        r=checked_parent(config())
        assets={str(Path(r['models']['mrt2_checkpoint']).resolve()):r['models']['mrt2_sha256']}
        assets.update({str((Path(r['models']['musiccoca'])/name).resolve()):sha for name,sha in r['models']['musiccoca_assets'].items()})
        def mock_asset_digest(path):
            key=str(Path(path).resolve())
            return assets[key] if key in assets else real_digest(path)
        async def run():
            for method in ['D1','D2','D3','D4','V1']:
                with self.subTest(method=method),tempfile.TemporaryDirectory() as folder,ExitStack() as stack:
                    s=protocol.spec()|{'output':folder};c=protocol.config(s);target=Path(folder)/'C'/('main_'+method);target.mkdir(parents=True)
                    (Path(folder)/'selection.json').write_bytes((common.absolute(s['baseline'])/'selection.json').read_bytes())
                    music=SimpleNamespace(_embed_batch_text=Mock(side_effect=AssertionError('No inference in startup test')),map_text_embeddings=Mock(side_effect=AssertionError('No inference in startup test')),tokenize=Mock(side_effect=AssertionError('No inference in startup test')))
                    model=SimpleNamespace(_style_model=music,_build_conditioning=Mock(side_effect=AssertionError('No generation in startup test')))
                    factory=Mock(return_value=model)
                    stack.enter_context(patch.dict(vars(magenta_rt),{'MagentaRT2Jax':factory}))
                    stack.enter_context(patch.object(common,'digest',side_effect=mock_asset_digest))
                    gpu=stack.enter_context(patch('evaluation.h4.gpu.GPU'))
                    gpu.return_value.info.return_value={'name':'mock GPU; no NVML calls'}
                    stack.enter_context(patch.object(server,'Monitor'))
                    direct=stack.enter_context(patch('evaluation.h4.engine.Direct'))
                    direct.return_value.ready={'mock_worker':True}
                    direct.return_value.infer.side_effect=AssertionError('No Direct inference in startup test')
                    stack.enter_context(patch.object(GeminiIO,'prepare'))
                    stack.enter_context(patch.object(GeminiIO,'infer_async',side_effect=AssertionError('No API calls in startup test')))
                    # Restore global overlays when each test app is closed.
                    for module,name in [(server,'Engine'),(server,'manifest')]:
                        stack.enter_context(patch.object(module,name,getattr(module,name)))
                    import evaluation.h4.analysis as analysis
                    stack.enter_context(patch.object(analysis,'require_freeze',analysis.require_freeze))
                    runtime.install(c);runtime.install(c)  # Installation must be idempotent.
                    base_engine=server.Engine;engines=[];logs=[]
                    def engine(*args,**kwargs):
                        value=base_engine(*args,**kwargs);engines.append(value);return value
                    def log(*args,**kwargs):
                        value=common.Events(*args,**kwargs);logs.append(value);return value
                    stack.enter_context(patch.object(server,'Engine',side_effect=engine))
                    stack.enter_context(patch.object(server,'Events',side_effect=log))
                    writes=stack.enter_context(patch.object(common,'publish',wraps=common.publish))
                    app=None
                    try:
                        app=server.application(c,method,target,allow_gemini=method=='V1',cap=150 if method=='V1' else None)
                        self.assertEqual(writes.call_count,1)
                        value=common.checked(target/'manifest.json')
                        self.assertEqual(value['sources'],protocol.source_pins())
                        self.assertEqual(value['method'],method);self.assertEqual(value['config'],c)
                        for sha in value['sources'].values():self.assertEqual(real_digest(target/'source_snapshot'/sha),sha)
                        async with app.router.lifespan_context(app):
                            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://offline') as client:
                                health=await client.get('/api/health');self.assertEqual(health.status_code,200)
                                self.assertEqual(health.json()['server_buffer_frames'],c['server']['buffer_frames'])
                                settings=await client.get('/h4/config');self.assertEqual(settings.json()['method'],method)
                                self.assertEqual(settings.json()['main'],c['main'])
                                for path in ['/','/static/app.js','/static/audio-worklet.js','/h4/harness.js']:
                                    self.assertEqual((await client.get(path)).status_code,200)
                        saved=(target/'manifest.json').read_bytes()
                        with self.assertRaisesRegex(ValueError,'Existing artifact differs'):
                            server.manifest(c,target,{'method':'changed'})
                        self.assertEqual((target/'manifest.json').read_bytes(),saved)
                        rows=[json.loads(line) for line in (target/'events.jsonl').read_text().splitlines()]
                        self.assertIn('server_ready',[row['event'] for row in rows])
                        self.assertFalse(any(row['event']=='audio_generated' for row in rows))
                    finally:
                        if app is None:
                            for value in engines:await value.close()
                        for value in logs:
                            if value.worker.is_alive():value.close()
        with patch('socket.socket.connect',side_effect=AssertionError('External sockets prohibited')):asyncio.run(run())

    def test_protocol_rejects_old_output_and_changed_direct_list(self):
        from evaluation.h4_fix.protocol import spec
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'config.json';s=spec();atomic(path,s|{'output':s['baseline']})
            with self.assertRaises(ValueError):spec(path)
            atomic(path,s|{'direct_methods':['D1']})
            with self.assertRaises(ValueError):spec(path)


if __name__=='__main__':unittest.main()
