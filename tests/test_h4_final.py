"""AGENTS30 regression coverage, no real models or external API calls."""
import asyncio
from contextlib import ExitStack
import gc
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from evaluation.h4_final.probe import Probe
from evaluation.h4_final import protocol,runtime


class FinalTests(unittest.TestCase):
    def test_probe_records_stall_without_writing_during_audio(self):
        async def run():
            p=Probe(protocol.spec()['diagnostics']);before=list(gc.callbacks)
            with patch.object(Path,'open',side_effect=AssertionError('No file IO during trace')):
                p.start();await asyncio.sleep(.03);time.sleep(.12);await asyncio.sleep(.03);await p.stop()
            self.assertTrue(any(r['event']=='loop_stall_stack' for r in p.rows))
            self.assertTrue(any(r['event']=='loop_lag' and r['elapsed_ms']>=100 for r in p.rows))
            self.assertEqual(gc.callbacks,before)
            with tempfile.TemporaryDirectory() as folder:
                p.save(Path(folder)/'trace.jsonl')
                with self.assertRaises(FileExistsError):p.save(Path(folder)/'trace.jsonl')
        asyncio.run(run())

    def test_probe_bounded_and_disabled(self):
        p=Probe(protocol.spec()['diagnostics']|{'max_events':2})
        for i in range(3):p.emit('test',i=i)
        self.assertEqual(p.overwritten,1);self.assertEqual([r['i'] for r in p.rows],[1,2])
        p=Probe(protocol.spec()['diagnostics']|{'enabled':False});p.emit('not_recorded');self.assertFalse(p.rows)

    def test_direct_instrumentation_preserves_bytes_output_and_mapper(self):
        from test_h4_io_fix import IOFixTests
        from evaluation.h4_fix.runtime import FixedEngine
        async def run():
            with tempfile.TemporaryDirectory() as folder:
                for method in ['D1','D2','D3','D4']:
                    e=IOFixTests().direct(folder,method);e.__class__=runtime.TraceEngine;e.probe=Probe(protocol.spec()['diagnostics'])
                    old=IOFixTests().direct(folder,method)
                    a=await FixedEngine.raw_direct(old,b'unchanged-image',7);b=await e.raw_direct(b'unchanged-image',7)
                    np.testing.assert_array_equal(a,b)
                    self.assertEqual((Path(folder)/'input_7.png').read_bytes(),b'unchanged-image')
                    self.assertTrue(any(r['event']=='direct_ipc_end' for r in e.probe.rows))
        asyncio.run(run())

    def test_original_application_all_methods_through_final_install(self):
        from test_h4_io_fix import IOFixTests
        from evaluation.h4 import server
        # Reuse the real application/manifest/health/static/shutdown regression,
        # now under the final CLI's overlay context rather than the AGENTS29 one.
        with ExitStack() as stack:
            for name in ['Runtime','application','overlay_app_js']:
                stack.enter_context(patch.object(server,name,getattr(server,name)))
            stack.enter_context(protocol.context())
            IOFixTests().test_application_initializes_with_single_signed_manifest()

    def test_final_child_entrypoint_and_subprocess_constants(self):
        import subprocess
        from evaluation.h4_fix import runner
        seen=[]
        with patch.object(subprocess,'Popen',side_effect=lambda cmd,**kw:seen.append((cmd,kw))):
            with protocol.context():
                runner.subprocess.Popen(['python','scripts/fixed_h4_realtime_benchmark.py','--server'],stderr=runner.subprocess.STDOUT,start_new_session=True)
        self.assertIn('scripts/final_h4_realtime_benchmark.py',seen[0][0])
        self.assertEqual(seen[0][1]['stderr'],subprocess.STDOUT)

    def test_history_carries_all_129_physical_requests(self):
        from evaluation.h4_fix import runner
        h=protocol.history(protocol.spec())
        self.assertEqual(h['count'],129);self.assertEqual(h['original_requests'],81);self.assertEqual(h['ag29_requests'],48)
        with protocol.context():
            preview=runner.plan(protocol.spec(),['V1'],200)
            self.assertEqual(preview['cumulative_reserved'],129)
            self.assertEqual(preview['remaining_physical_budget'],71)

    def test_overlay_rejects_changed_audio_paths(self):
        with self.assertRaises(ValueError):runtime.overlay_app_js('changed')
        with self.assertRaises(ValueError):runtime.overlay_harness('changed')

    def test_instrumented_producer_fifo_preserves_state_frames_and_samples(self):
        from types import SimpleNamespace
        import threading
        from evaluation.h4 import server
        from evaluation.h4_fix import protocol as base
        from magenta_rt.realtime_server import PromptSnapshot
        from test_h4_realtime import Log
        with ExitStack() as stack,tempfile.TemporaryDirectory() as folder:
            for name in ['Runtime','application','overlay_app_js','Engine','manifest']:
                stack.enter_context(patch.object(server,name,getattr(server,name)))
            import evaluation.h4.analysis as analysis
            stack.enter_context(patch.object(analysis,'require_freeze',analysis.require_freeze))
            c=base.config(protocol.spec());runtime.install(c)
            rt=server.Runtime.__new__(server.Runtime);rt.c=c;rt.method='D3';rt.events=Log();rt.probe=Probe(c['io_fix']['diagnostics'])
            rt.styles={};rt.local=threading.local();rt.last_generated=None;rt.frame_counter=0;rt.ring=None
            # No heartbeat task is needed for these synchronous hook checks.
            web=server.original_web();rt.bindings(web)
            class Model:
                def generate(self,**kw):
                    i=(kw['state'] or 0)+1
                    return SimpleNamespace(sample_rate=48000,num_channels=2,num_samples=1920,samples=np.full((1920,2),i,np.float32)),i
            ring=web.StereoRingBuffer(3*1920)
            producer=web.JaxRealtimeProducer(mrt=Model(),prompt=SimpleNamespace(get=lambda:PromptSnapshot('mock',None,0)),ring_buffer=ring)
            producer.start();ids=[]
            try:
                for i in range(1,7):
                    self.assertTrue(ring.wait_for_available(1920,2));samples,missing=ring.read(1920)
                    self.assertEqual(missing,0);self.assertTrue(np.all(samples==i));ids.append(ring.last_read['frame_id'])
            finally:producer.stop();producer.join(2)
            self.assertEqual(ids,list(range(1,7)))
            frames=[r for r in rt.events.rows if r['event']=='audio_generated']
            self.assertEqual(sum(r['state_reset'] for r in frames),1)
            self.assertTrue(any(r['event']=='fifo_read' for r in rt.probe.rows))
            self.assertTrue(any(r['event']=='generate_begin' for r in rt.probe.rows))


if __name__=='__main__':unittest.main()
