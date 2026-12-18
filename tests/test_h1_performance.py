"""Artificial manifests/processes only; no Test, model forward or API calls."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from evaluation.h1.common import atomic, read, digest
from evaluation.h1.performance.timing import rtf, seconds, span
from evaluation.h1.performance.extraction import extract
from evaluation.h1.performance.aggregation import aggregate, statistics
from evaluation.h1.performance.memory import sample, summarize, number
from evaluation.h1.performance.monitor import watch
from scripts.h1_performance_check import main


class Timing(unittest.TestCase):
    def test_rtf_duration_separate_and_missing(self):
        self.assertEqual(rtf(4,20),.2)
        self.assertIsNone(rtf(None,20))
        for v in (-1,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):seconds(v)
        with self.assertRaises(ValueError):rtf(4,0)

    def test_missing_statistics_do_not_impute_zero(self):
        s=statistics([None,None]);self.assertEqual(s['n'],0);self.assertEqual(s['missing'],2)
        self.assertTrue(all(s[k] is None for k in ('mean','median','std','p95','max')))
        self.assertEqual(statistics([1,None,3])['median'],2)

    def test_nested_spans_are_not_summed(self):
        ticks=iter((0,10,20,100));r={}
        with span(r,'outer',clock=lambda:next(ticks)):
            with span(r,'inner',clock=lambda:next(ticks)):pass
        self.assertEqual(r,{'inner':1e-8,'outer':1e-7})


class Extraction(unittest.TestCase):
    def fixture(self,root,journal=True,mode='pilot'):
        row={'id':'mock','group_id':'group','split':'test' if mode=='main' else 'val','image_sha256':'synthetic'}
        plan={'mode':mode,'signature':'MOCK','selected':[row],'methods':['V1','D1'],
              'config':{},'models':{'methods':{'V1':{},'D1':{}},'mrt2_sha256':'mock-sha'},'sources':{},'environments':{}}
        atomic(root/'plan.json',plan);atomic(root/'logs/generation_environment.json',{'initialization_seconds':14.5})
        for method in plan['methods']:
            folder=root/('conditions' if method.startswith('V') else 'embeddings')/method
            item={'status':'complete','id':'mock','image_sha256':'synthetic','seconds':.2}
            if method.startswith('V'):
                item.update(tags=['calm','piano','slow'],attempts=[{'seconds':10.,'status':'complete'}],
                            response={'usage':{}},seconds_including_cache=.003 if not journal else 10.01)
                if journal:atomic(folder/'mock_attempts.json',{'attempts':item['attempts'],'response':item['response']})
            atomic(folder/'mock.json',item)
            wav=root/'audio'/('mock_'+method+'.wav');wav.parent.mkdir(exist_ok=True);wav.write_bytes(b'artificial audio placeholder')
            atomic(root/'audio'/('mock_'+method+'.json'),{'image_id':'mock','method':method,'status':'complete','registration':'MOCK',
                   'seconds':4.,'audio':{'seconds':20.},'actual_conditioning':{'streaming_steps':500},'wav':str(wav.relative_to(root)),'wav_sha256':digest(wav)})
        atomic(root/'summary.json',{'status':'complete','registration':'MOCK','files':{str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()}})

    def test_cache_hit_is_not_current_inference(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root,journal=False);v=extract(root);r=v['records'][0]
            self.assertEqual(r['cache_status'],'cache_reused_no_current_journal')
            self.assertIsNone(r['timing_seconds']['vlm_response'])
            self.assertEqual(r['historical_vlm_response_seconds'],10.)
            self.assertEqual(r['observed_current_condition_seconds'],.003)
            self.assertEqual(r['mrt2']['rtf'],.2)
            s=aggregate(v,root/'new_aggregation')
            self.assertEqual(s['methods']['V1']['current_seconds']['vlm_response']['n'],0)
            self.assertIsNone(s['methods']['V1']['current_seconds']['vlm_response']['mean'])
            self.assertEqual(s['methods']['D1']['current_seconds']['vlm_response']['not_applicable'],1)
            self.assertEqual(s['methods']['D1']['current_seconds']['vlm_response']['missing'],0)

    def test_journal_and_direct_historical_scope(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root);r=extract(root)['records']
            self.assertEqual(r[0]['timing_seconds']['vlm_response'],10.)
            self.assertIsNone(r[1]['timing_seconds']['image_encoder'])
            self.assertIsNone(r[1]['timing_seconds']['projection_mlp'])
            self.assertEqual(r[1]['historical_producer_seconds'],.2)
            self.assertEqual(r[1]['cache_status'],'unknown')
            self.assertIsNone(r[1]['timing_seconds']['model_load'])
            self.assertEqual(r[1]['mrt2']['initialization_seconds_shared'],14.5)

    def test_main_requires_explicit_read(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root,mode='main')
            with self.assertRaisesRegex(ValueError,'explicit'):extract(root)
            self.assertEqual(extract(root,allow_main=True)['mode'],'main')

    def test_unchanged_wav_and_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root);p=root/'audio/mock_V1.wav';original=digest(p)
            extract(root);self.assertEqual(digest(p),original)
            p.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):extract(root)

    def test_external_memory_is_stage_level_not_method_mrt2_peak(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root);v=extract(root)
            shared={'role':'generate','method':None,'pid':11,'gpu_uuid':'MOCK-GPU',
                    'sampled_peak_used_mib':1234.,'first_observed_used_mib':100.,'last_observed_used_mib':900.,'scope':'whole worker, not image/module'}
            v['external_memory']={'worker_processes':[shared]}
            s=aggregate(v,root/'aggregation_with_observer')
            self.assertEqual(s['external_memory']['worker_processes'][0]['method'],None)
            self.assertTrue((root/'aggregation_with_observer/memory_stages.csv').exists())
            for row in v['records']:self.assertIsNone(row['gpu_memory']['driver_process_peak_used_mib'])


class Memory(unittest.TestCase):
    cfg={'sample_interval_seconds':.01,'query_timeout_seconds':.1,'ollama_ps_enabled':False}

    def test_missing_backend_is_null(self):
        with patch('evaluation.h1.performance.memory.query',side_effect=FileNotFoundError):
            s=sample(self.cfg)
        self.assertIsNone(s['gpus']);self.assertIsNone(s['processes'])
        self.assertEqual(summarize([s])['gpu_device_wide'],{})
        self.assertIsNone(summarize([s])['torch_peak_allocated_mib'])
        self.assertIsNone(number('N/A'))
        self.assertIsNone(number('nan'));self.assertIsNone(number('-1'))

    def test_whole_gpu_worker_and_allocator_not_mixed(self):
        s={'gpus':[{'uuid':'gpu','name':'mock','used_mib':9000}],
           'processes':[{'role':'project','method':'D1','pid':1,'gpu_uuid':'gpu','used_mib':500,'is_child_tree':True},
                        {'role':'other','method':None,'pid':2,'gpu_uuid':'gpu','used_mib':8500,'is_child_tree':False},
                        {'role':'ollama_runner','method':None,'pid':3,'gpu_uuid':'gpu','used_mib':4096,'is_child_tree':False}],
           'ollama_models':[{'model':'mock','size_vram_bytes':1000}], 'collection_seconds':.001,'collector_thread_cpu_seconds':.0001}
        r=summarize([s]);self.assertEqual(r['gpu_device_wide']['gpu']['sampled_peak_used_mib'],9000)
        self.assertEqual(r['worker_processes'][0]['sampled_peak_used_mib'],500)
        self.assertEqual(len(r['worker_processes']),1);self.assertIsNone(r['torch_peak_reserved_mib'])
        self.assertEqual(r['ollama_driver_processes'][0]['sampled_peak_used_mib'],4096)
        self.assertIsNone(r['post_load_memory'])

    def test_external_observer_success_and_child_failure_preserved(self):
        def fake(*args):return {'gpus':[],'processes':[],'ollama_models':[],'collection_seconds':.001,'collector_thread_cpu_seconds':.0001}
        for code in (0,3):
            with self.subTest(code=code),tempfile.TemporaryDirectory() as td:
                output=Path(td)/'observer'
                r=watch([sys.executable,'-B','-c',f'import time; time.sleep(.03); print("ARTIFICIAL"); raise SystemExit({code})'],output,self.cfg,sample_fn=fake)
                self.assertEqual(r['exit_code'],code);self.assertGreater(r['observed_command_wall_seconds'],.02)
                self.assertIn('ARTIFICIAL',(output/'child.log').read_text());self.assertTrue((output/'samples.jsonl').is_file())

    def test_telemetry_failure_does_not_kill_successful_child(self):
        with tempfile.TemporaryDirectory() as td:
            def bad(*args):raise RuntimeError('artificial sampler unavailable')
            r=watch([sys.executable,'-B','-c','print("ARTIFICIAL")'],Path(td)/'observer',self.cfg,sample_fn=bad)
            self.assertEqual(r['exit_code'],0);self.assertEqual(r['status'],'complete_with_observer_errors')


class Guards(unittest.TestCase):
    def test_main_is_explicit_and_pending_prevents_execution(self):
        with patch('evaluation.h1.performance.monitor.watch',side_effect=AssertionError('No execution')):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main(['--monitor-main'])
            with patch('evaluation.h1.performance.audit.audit',return_value={'pending':['freeze missing']}):
                with self.assertRaisesRegex(ValueError,'Main not started'):main(['--monitor-main','--execute','--output','unused'])


if __name__=='__main__':unittest.main()
