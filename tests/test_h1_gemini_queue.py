"""Synthetic images/HTTP only; never contacts Gemini or reads Test media."""
import asyncio
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.h1.common import atomic, identity, read, digest
from evaluation.h1.conditions import cache_value, request_identity
from evaluation.h1.performance.gemini_queue import RequestQueue, infer_once, prefetch, validate
from evaluation.h1.performance.memory import SummaryAccumulator, summarize

CONFIG = {'schema': 'h1_gemini_queue_v1', 'enabled': True, 'request_interval_seconds': 300,
          'max_backoff_seconds': 3600, 'max_retry_wait_seconds_per_image': 259200}
MODEL = {'key': 'gemini', 'provider': 'gemini', 'model': 'gemini-3.5-flash-lite'}
SETTINGS = {'max_transport_attempts': 2, 'prompt': 'synthetic prompt', 'allow_extra_tags': False}


class FakeClock:
    def __init__(self):
        self.now = 1000.
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class QueueTests(unittest.TestCase):
    def make(self, root, outcomes, config=None):
        fake = FakeClock()
        pending = iter(outcomes)
        calls = []
        async def infer(model, jpeg, settings, path):
            calls.append((fake.time(), model, jpeg, settings.copy()))
            outcome = next(pending)
            fake.now += 2
            entry = {'attempt': 1, 'seconds': 2., 'status': 'complete' if outcome == 200 else 'failed',
                     'http_status': None if outcome == 200 else outcome, 'exception_type': 'MockError',
                     'retryable_transport': outcome in (None, 429, 500, 502, 503, 504)}
            atomic(path, {'attempts': [entry], 'response': {}})
            if outcome != 200:
                raise RuntimeError('This artificial provider text must never be logged')
            return {'attempts': [entry], 'response': {}, 'raw': 'calm, piano, slow'}
        queue = RequestQueue(config or CONFIG, root, root/'state.json', sleep=fake.sleep,
                             wall=fake.time, clock=fake.time, infer=infer)
        return queue, fake, calls

    def test_five_minute_pacing_and_backoff_excludes_waits(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            queue, clock, calls = self.make(Path(td), [429, 429, 200, 200])
            result = queue.request(MODEL, b'fake jpeg', SETTINGS, 'first')
            queue.request(MODEL, b'next jpeg', SETTINGS, 'second')
            self.assertEqual(clock.sleeps, [300, 600, 300])
            self.assertEqual(queue.wait_seconds, 1200)
            self.assertEqual(queue.response_seconds, 8)
            self.assertEqual(sum(x['seconds'] for x in result['attempts']), 6)
            self.assertEqual([x['attempt'] for x in result['attempts']], [1, 2, 3])
            self.assertTrue(all(x[3] == SETTINGS for x in calls))
            self.assertNotIn('artificial provider text', (Path(td)/'events.jsonl').read_text())

    def test_daily_quota_backoff_is_capped_then_recovers(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            queue, clock, _ = self.make(Path(td), [429]*7+[200])
            queue.request(MODEL, b'fake', SETTINGS, 'key')
            self.assertEqual(clock.sleeps, [300, 600, 1200, 2400, 3600, 3600, 3600])

    def test_nonretryable_stops_without_content_retry(self):
        for outcomes, count in (([403], 1), ([400], 1)):
            with self.subTest(outcomes=outcomes), tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
                queue, _, calls = self.make(Path(td), outcomes)
                with self.assertRaises(RuntimeError): queue.request(MODEL, b'fake', SETTINGS, 'key')
                self.assertEqual(len(calls), count)
                self.assertEqual(read(Path(td)/'items/key.json')['status'], 'retrying_or_failed')

    def test_timeout_and_503_can_recover_after_more_than_two_attempts(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            queue, clock, calls = self.make(Path(td), [None, 503, 503, 200],
                                           {**CONFIG, 'request_interval_seconds': 120})
            result = queue.request(MODEL, b'fake', SETTINGS, 'key')
            self.assertEqual(len(calls), 4)
            self.assertEqual(clock.sleeps, [120, 240, 480])
            self.assertEqual([a['status'] for a in result['attempts']], ['failed']*3+['complete'])
            self.assertEqual(queue.wait_seconds, 840)
            self.assertEqual(queue.response_seconds, 8)

    def test_server_failures_still_stop_at_per_image_time_budget(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            queue, _, calls = self.make(Path(td), [503]*10, {**CONFIG, 'max_retry_wait_seconds_per_image': 500})
            with self.assertRaisesRegex(RuntimeError, 'retry budget exhausted'):
                queue.request(MODEL, b'fake', SETTINGS, 'key')
            self.assertEqual(len(calls), 2)
            self.assertTrue((Path(td)/'attempts/key/00002.json').exists())

    def test_quota_budget_stops_and_preserves_attempts(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            queue, _, calls = self.make(Path(td), [429]*10, {**CONFIG, 'max_retry_wait_seconds_per_image': 500})
            with self.assertRaisesRegex(RuntimeError, 'retry budget exhausted'):
                queue.request(MODEL, b'fake', SETTINGS, 'key')
            self.assertEqual(len(calls), 2)
            self.assertTrue((Path(td)/'attempts/key/00002.json').exists())

    def test_restart_preserves_last_request_deadline(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            atomic(root/'state.json', {'last_request_finished_unix': 950.})
            queue, clock, _ = self.make(root, [200])
            queue.request(MODEL, b'fake', SETTINGS, 'key')
            self.assertEqual(clock.sleeps, [250.])

    def test_cache_keys_and_hits_use_original_contract_without_sleep(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td); cache = root/'cache'
            rows = [{'id': str(i), 'image_sha256': 'synthetic'+str(i), 'image_path': '/never-read-this-file'} for i in range(2)]
            reg = {'signature': 'MOCK', 'config': {'cache': str(root), 'vlm': SETTINGS}, 'models': {'methods': {'V1': MODEL}},
                   'preprocess': {'test': True}, 'dataset': {'sets': {'main': rows}}}
            for row in rows:
                key = request_identity(MODEL, row['image_sha256'], identity(SETTINGS['prompt']), SETTINGS, reg['preprocess'])
                cache_value(root/'vlm_text', key, lambda: {'raw': 'calm, piano, slow', 'attempts': []})
            with patch.object(RequestQueue, 'request', side_effect=AssertionError('No request/sleep for cache hit')):
                prefetch(reg, root/'output', CONFIG)
            s = read(root/'output/summary.json')
            self.assertEqual(s['completed'], 2); self.assertEqual(s['cache_reused_count'], 2)
            self.assertEqual(s['requests'], 0); self.assertEqual(s['wait_seconds'], 0)

    def test_invalid_operational_config(self):
        for value in (0, -1, True, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate({**CONFIG, 'request_interval_seconds': value})
        with self.assertRaises(ValueError):
            validate({**CONFIG, 'continue_after_invalid_output': 'true'})

    def test_invalid_cache_retained_and_later_collection_continues_but_blocks_main(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            image = root/'synthetic_image'; image.write_bytes(b'fake input, decoder mocked')
            rows = [{'id': 'invalid', 'image_sha256': 'cached-invalid', 'image_path': '/never-read'},
                    {'id': 'later', 'image_sha256': digest(image), 'image_path': str(image)}]
            reg = {'signature': 'MOCK', 'config': {'cache': str(root), 'vlm': SETTINGS},
                   'models': {'methods': {'V1': MODEL}}, 'preprocess': {'test': True}, 'dataset': {'sets': {'main': rows}}}
            key = request_identity(MODEL, rows[0]['image_sha256'], identity(SETTINGS['prompt']), SETTINGS, reg['preprocess'])
            cache_value(root/'vlm_text', key, lambda: {'raw': 'calm, piano, slow, ambient, soft, dreamy', 'attempts': []})
            invalid_cache = root/'vlm_text'/(key+'.json'); before = digest(invalid_cache)
            with patch('magenta_rt.vlm.prepare_image', return_value=b'fake jpeg'), \
                 patch.object(RequestQueue, 'request', return_value={'raw': 'calm, piano, slow', 'attempts': []}) as request:
                with self.assertRaisesRegex(RuntimeError, 'Main not started'):
                    prefetch(reg, root/'output', {**CONFIG, 'continue_after_invalid_output': True})
            self.assertEqual(request.call_count, 1)  # Only the later image, never regenerate the invalid response.
            s = read(root/'output/summary.json')
            self.assertEqual(s['status'], 'blocked_invalid_outputs')
            self.assertEqual(s['completed'], 1); self.assertEqual(s['processed'], 2)
            self.assertEqual(s['invalid_count'], 1)
            self.assertEqual(read(root/'output/validation_errors.json')['errors'][0]['image_id'], 'invalid')
            self.assertEqual(digest(invalid_cache), before)
            self.assertEqual(read(root/'output/progress.json')['event'], 'collection_blocked_invalid_outputs')

    def test_strict_invalid_output_does_not_start_later_requests(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            rows = [{'id': str(i), 'image_sha256': 'synthetic'+str(i), 'image_path': '/never-read'} for i in range(2)]
            reg = {'signature': 'MOCK', 'config': {'cache': str(root), 'vlm': SETTINGS},
                   'models': {'methods': {'V1': MODEL}}, 'preprocess': {}, 'dataset': {'sets': {'main': rows}}}
            key = request_identity(MODEL, rows[0]['image_sha256'], identity(SETTINGS['prompt']), SETTINGS, {})
            cache_value(root/'vlm_text', key, lambda: {'raw': 'one, two, three, four, five, six', 'attempts': []})
            with patch.object(RequestQueue, 'request', side_effect=AssertionError('No retry or later request')):
                with self.assertRaisesRegex(ValueError, '6 tags'):
                    prefetch(reg, root/'output', CONFIG)
            self.assertEqual(read(root/'output/summary.json')['status'], 'incomplete')


class StreamingMemory(unittest.TestCase):
    def test_incremental_matches_batch_without_retaining_samples(self):
        values = []
        acc = SummaryAccumulator()
        for n in range(30):
            s = {'gpus': [{'uuid': 'mock', 'name': 'fake', 'used_mib': n % 7}],
                 'processes': [{'role': 'generate', 'method': None, 'pid': 10, 'gpu_uuid': 'mock',
                                'used_mib': n % 5, 'is_child_tree': True}],
                 'ollama_models': [], 'errors': [{'scope': 'fake'}] if n % 3 == 0 else [],
                 'collection_seconds': .01, 'collector_thread_cpu_seconds': .001}
            values.append(s); acc.add(s)
        actual, expected = acc.summary().copy(), summarize(values)
        for key in ('collection_seconds_sum', 'collector_thread_cpu_seconds_sum'):
            self.assertAlmostEqual(actual.pop(key), expected.pop(key))
        self.assertEqual(actual, expected)
        self.assertEqual(len(acc.workers), 1)
        self.assertFalse(hasattr(acc, 'samples'))


class Launcher(unittest.TestCase):
    def test_unresolved_outputs_prevent_frozen_main_subprocess(self):
        from scripts.h1_throttled_main import main
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); (root/'registration.json').write_text('{}')
            config = {'output': str(root), 'vlm': {'external_api_approved': True}}
            with patch.dict(os.environ, {'GEMINI_API_KEY': 'mock-key'}), \
                 patch('evaluation.h1.pipeline.config_parts', return_value=config), \
                 patch('evaluation.h1.pipeline.registration', return_value={}), \
                 patch('evaluation.h1.common.read', return_value=CONFIG), \
                 patch('evaluation.h1.performance.gemini_queue.prefetch', side_effect=RuntimeError('Main not started')), \
                 patch('scripts.h1_throttled_main.subprocess.run', side_effect=AssertionError('Main must remain blocked')):
                with self.assertRaisesRegex(RuntimeError, 'Main not started'):
                    main(['--execute', '--generation-config', 'mock', '--queue-config', 'mock', '--queue-output', str(root/'queue')])

    def test_main_monitor_selects_paced_child_by_default_without_execution(self):
        from scripts.h1_performance_check import main
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            def fake_read(path):
                return {'performance_logging.json': {'sample_interval_seconds': 1, 'query_timeout_seconds': 3},
                        'benchmark.json': {'output': str(root/'generation'), 'vlm': {'ollama_host': 'http://127.0.0.1:21434'}},
                        'registration.json': {'config': {'python': {'mrt2': '/synthetic/python'}},
                                              'dataset': {'sets': {'main': [{}]*625}}},
                        'gemini_queue.json': CONFIG,
                        'local_vlm_first5.json': {'schema': 'h1_local_vlm_first5_v1', 'enabled': True,
                                                'methods': ['V2', 'V3'], 'max_fields': 5,
                                                'archive_root': 'outputs/evaluation/synthetic-local-archive'}}[Path(path).name]
            with patch('scripts.h1_performance_check.read', side_effect=fake_read), \
                 patch('evaluation.h1.performance.audit.audit', return_value={'pending': []}), \
                 patch('evaluation.h1.performance.monitor.watch', return_value={'status': 'complete', 'exit_code': 0}) as watch:
                self.assertEqual(main(['--monitor-main', '--execute', '--output', str(root/'observer')]), 0)
                command = watch.call_args.args[0]
                self.assertEqual(Path(command[2]).name, 'h1_throttled_main.py')
                self.assertIn('--execute', command)
                self.assertEqual(command[command.index('--queue-output')+1], str(root/'observer/gemini_queue'))


class SDKTransport(unittest.TestCase):
    def test_sdk_has_no_hidden_429_retry_and_payload_matches_frozen_backend(self):
        # Run this test with the registered MRT2 interpreter (google-genai).
        try:
            from google import genai
            import httpx
        except ImportError:
            self.skipTest('google-genai/httpx not installed in this interpreter')
        from magenta_rt.vlm import INSTRUCTION, VlmBackend
        settings = {**SETTINGS, 'prompt': INSTRUCTION, 'timeout_seconds': 10,
                    'gemini_pricing': {'input_usd_per_million_tokens': None, 'output_usd_per_million_tokens': None}}
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(429, json={'error': {'code': 429, 'message': 'synthetic quota', 'status': 'RESOURCE_EXHAUSTED'}})
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {'GEMINI_API_KEY': 'synthetic-not-a-real-key'}):
            path = Path(td)/'attempt.json'
            with self.assertRaises(RuntimeError):
                asyncio.run(infer_once(MODEL, b'synthetic image', settings, path, transport=httpx.MockTransport(handler)))
            self.assertEqual(len(requests), 1)
            body = requests[0]
            baseline = []
            def original_handler(request):
                baseline.append(json.loads(request.content))
                return httpx.Response(200, json={'candidates': [{'content': {'parts': [{'text': 'calm, piano, slow'}],
                                                                            'role': 'model'}, 'finishReason': 'STOP'}]})
            async def original_request():
                backend = VlmBackend('gemini')
                await backend.close()
                backend.client = genai.Client(api_key='synthetic-not-a-real-key', http_options={
                    'async_client_args': {'transport': httpx.MockTransport(original_handler)}}).aio
                try:
                    return await backend.infer(b'synthetic image')
                finally:
                    await backend.close()
            self.assertEqual(asyncio.run(original_request()), 'calm, piano, slow')
            # Compare fully serialized HTTP bodies, including image bytes,
            # defaults, temperature/seed/output limit/thinking and prompt.
            self.assertEqual(body, baseline[0])
            self.assertEqual(read(path)['attempts'][0]['http_status'], 429)
            self.assertNotIn('synthetic-not-a-real-key', path.read_text())


if __name__ == '__main__': unittest.main()
