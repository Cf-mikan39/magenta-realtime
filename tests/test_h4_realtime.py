"""H4 transport/queue/measurement tests; no neural model or real API calls."""
import asyncio
import contextlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from evaluation.h4.common import config,percentiles
from evaluation.h4.engine import adopt,Engine
from evaluation.h4.analysis import trial_summary
from evaluation.h4.server import Runtime,original_web,overlay_app_js,overlay_worklet


class Log:
    def __init__(self):self.rows=[];self.trial='mock'
    def emit(self,event,**data):self.rows.append({'event':event,'t':time.perf_counter(),'trial':self.trial,**data})


class H4Tests(unittest.TestCase):
    def test_shared_gpu_guard_allows_only_owned_parent_and_worker(self):
        from evaluation.h4.direct_worker import checked_shared_device
        from types import SimpleNamespace
        with patch('os.getppid',return_value=100),patch('os.getpid',return_value=101),patch.object(Path,'read_bytes',return_value=b'h4_realtime_benchmark.py --server'):
            with patch('subprocess.run',return_value=SimpleNamespace(stdout='100\n101\n')):
                self.assertEqual(checked_shared_device('cuda',100),'cuda')
            with patch('subprocess.run',return_value=SimpleNamespace(stdout='100\n999\n')):
                with self.assertRaisesRegex(RuntimeError,'Unrelated'):checked_shared_device('cuda',100)
            with self.assertRaisesRegex(RuntimeError,'parent'):checked_shared_device('cuda',999)

    def test_adoption_is_original_first5_before_dedup(self):
        tags,policy=adopt('calm, calm, piano, ambient, slow, guitar')
        self.assertEqual(tags,['calm','piano','ambient','slow']);self.assertTrue(policy['first5_applied'])
        self.assertNotIn('guitar',tags)

    def test_latency_join_uses_calibrated_clock_and_keeps_missing_updates(self):
        rows=[{'event':'browser','kind':'t0','sequence':1,'t0_server_seconds':10.,'clock_error_bound_ms':.4},
              {'event':'browser','kind':'t0','sequence':2,'t0_server_seconds':20.,'clock_error_bound_ms':.4},
              {'event':'t2_embedding','sequence':1,'t':10.1},
              {'event':'t2_rvq_t3','sequence':1,'t':10.12},
              {'event':'t4_send','sequence':1,'t':10.2,'frame_id':1},
              {'event':'browser','kind':'t5','t5_server_seconds':10.3,'frame':{'sequence':1,'frame_id':1}},
              {'event':'audio_generated','compute_ms':20.,'state_reset':True},
              {'event':'audio_generated','compute_ms':60.,'state_reset':False}]
        s=trial_summary(rows)
        self.assertEqual(s['rtf']['mean'],1.);self.assertEqual(s['deadline_miss_rate'],.5)
        self.assertEqual(s['submitted_updates'],2);self.assertEqual(s['missing_apply_rate'],.5)
        self.assertAlmostEqual(s['latency']['browser_graph_ms_estimate']['mean'],300.)
        self.assertEqual(s['latency']['rvq_apply_ms']['n'],1)
        self.assertIsNone(s['updates'][1]['rvq_apply_ms'])

    def test_overlays_preserve_original_files_and_require_known_forwarding(self):
        root=Path(__file__).resolve().parents[1]/'examples/linux_web'
        source=(root/'app.js').read_text();worklet=(root/'audio-worklet.js').read_text()
        self.assertIn('h4: window.__h4NextFrame',overlay_app_js(source))
        self.assertIn('h4_played',overlay_worklet(worklet))
        self.assertEqual(source,(root/'app.js').read_text())
        with self.assertRaises(ValueError):overlay_app_js('changed')

    def test_latest_pending_queue_drops_second_but_preserves_inflight(self):
        async def test():
            from PIL import Image
            import io
            image=io.BytesIO();Image.new('RGB',(8,8),'red').save(image,format='PNG')
            rt=Runtime.__new__(Runtime);rt.method='V2';rt.events=Log();rt.styles={};rt.ring=None;rt.c=config()
            entered=asyncio.Event();release=asyncio.Event();calls=[];messages=[]
            class FakeEngine:
                async def vlm(self,jpeg):
                    calls.append(1)
                    if len(calls)==1:entered.set();await release.wait()
                    return 'calm, piano'
            class Encoder:
                async def encode(self,texts):return [np.ones(768,dtype=np.float32) for _ in texts]
            async def send(value):messages.append(value)
            rt.engine=FakeEngine();web=original_web();rt.bindings(web)
            condition=web.VisualConditioning([web.PromptDefinition(0,'ambient',1.)],[np.ones(768,dtype=np.float32)],ratio=0)
            session=web.VisualSession(condition,Encoder(),send,host='unused',inference_lock=asyncio.Lock())
            try:
                await session.configure({'enabled':True,'mode':'camera','model':'gemma','generation':1,'ratio':'0:1'})
                session.submit(image.getvalue(),1,1);await asyncio.wait_for(entered.wait(),2)
                session.submit(image.getvalue(),1,2);session.submit(image.getvalue(),1,3);release.set()
                for _ in range(100):
                    if len([m for m in messages if m['type']=='visual_applied'])==2:break
                    await asyncio.sleep(.01)
                self.assertEqual([m['sequence'] for m in messages if m['type']=='visual_applied'],[1,3])
                self.assertTrue(any(r['event']=='queue_replaced' and r['sequence']==2 for r in rt.events.rows))
            finally:await session.close()
        asyncio.run(test())

    def test_gemini_requires_flags_and_persistent_cap_without_network(self):
        async def test():
            class Backend:
                def __init__(self,*args,**kwargs):pass
                async def infer(self,jpeg):return 'calm, piano'
                async def close(self):pass
            async def infer_once(*args,**kwargs):return {'raw':'calm, piano'}
            with tempfile.TemporaryDirectory() as td:
                c=config()|{'output':td};e=Engine(c,'V1',None,td,Log())
                with self.assertRaises(ValueError):await e.vlm(b'fake')
                e=Engine(c,'V1',None,td,Log(),allow_gemini=True,cap=1)
                with patch.dict(os.environ,{'GEMINI_API_KEY':'fake-never-transmitted'}),patch('magenta_rt.vlm.VlmBackend',Backend),patch('evaluation.h1.performance.gemini_queue.infer_once',infer_once):
                    self.assertEqual(await e.vlm(b'fake'),'calm, piano')
                    e2=Engine(c,'V1',None,td,Log(),allow_gemini=True,cap=1)
                    with self.assertRaisesRegex(RuntimeError,'cap'):await e2.vlm(b'fake')
                self.assertEqual(json.loads((Path(td)/'gemini/state.json').read_text())['physical_requests'],1)
        asyncio.run(test())


if __name__=='__main__':unittest.main()
