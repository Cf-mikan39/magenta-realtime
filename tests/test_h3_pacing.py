"""Offline checks for the operational H3 scheduling amendment."""
import json
import os
from pathlib import Path
import tempfile
import signal
import unittest
from evaluation.h3.common import atomic, read, checked
from evaluation.h3.requests import Queue
from scripts.h3_stability_pacing import pacing_queue, read_pacing


class PacingTests(unittest.TestCase):
    def test_unknown_request_requires_explicit_key_and_keeps_original_count(self):
        async def infer(model, jpeg, settings, path):
            value = {'raw': 'calm, piano', 'response': {'raw': 'calm, piano'}, 'attempts': [{'status': 'complete'}]}
            atomic(path, value); return value
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); key = 'a'*64
            missing = root/'attempts'/key/'000001.json'
            atomic(root/'state.json', {'physical_requests': 8, 'not_before': 0,
                'in_flight_key': key, 'in_flight_journal': str(missing)})
            config = {'min_interval_seconds': 10, 'max_backoff_seconds': 3600, 'retry_budget_seconds_per_item': 7200}
            pacing = {'gemini_min_interval_seconds': 5}
            q = pacing_queue(Queue, pacing, {})(root, config, 9, infer=infer)
            with self.assertRaisesRegex(RuntimeError, 'unknown completion'):
                q.request({'model': 'mock'}, b'image', {'timeout_seconds': 5}, key)
            q = pacing_queue(Queue, pacing, {}, key)(root, config, 9, infer=infer)
            q.request({'model': 'mock'}, b'image', {'timeout_seconds': 5}, key)
            self.assertEqual(read(root/'state.json')['physical_requests'], 9)
            self.assertEqual(read(missing)['attempts'][0]['status'], 'interrupted_unknown')
            self.assertEqual(read(missing.with_name('000002.json'))['attempts'][0]['status'], 'complete')
            audit = checked(next((root/'interrupted_requests').glob('*.json')))
            self.assertEqual(audit['before']['physical_requests'], 8)
            self.assertTrue(audit['duplicate_accounting_possible'])
            # Repeating the command reuses the response, without a third call.
            q.request({'model': 'mock'}, b'image', {'timeout_seconds': 5}, key)
            self.assertEqual(read(root/'state.json')['physical_requests'], 9)

    def test_ctrl_c_waits_for_journal_then_stops_and_resumes_without_new_call(self):
        calls = []
        previous = signal.getsignal(signal.SIGINT)
        async def infer(model, jpeg, settings, path):
            calls.append(1)
            os.kill(os.getpid(), signal.SIGINT)
            value = {'raw': 'calm, piano', 'response': {'raw': 'calm, piano'}, 'attempts': [{'status': 'complete'}]}
            atomic(path, value); return value
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q = pacing_queue(Queue, {'gemini_min_interval_seconds': 5}, {})(root,
                {'min_interval_seconds': 10, 'max_backoff_seconds': 3600, 'retry_budget_seconds_per_item': 7200}, 1, infer=infer)
            with self.assertRaises(KeyboardInterrupt):
                q.request({'model': 'mock'}, b'image', {'timeout_seconds': 5}, 'a')
            self.assertEqual(signal.getsignal(signal.SIGINT), previous)
            self.assertNotIn('in_flight_key', read(root/'state.json'))
            self.assertTrue((root/'responses/a.json').exists())
            q.request({'model': 'mock'}, b'image', {'timeout_seconds': 5}, 'a')
            self.assertEqual(len(calls), 1)

    def test_five_second_interval_preserves_cache_payload_and_cap(self):
        config = {'min_interval_seconds': 10, 'max_backoff_seconds': 3600, 'retry_budget_seconds_per_item': 7200}
        pacing = {'gemini_min_interval_seconds': 5, 'reason': 'mock'}
        clock = [100.]; waits = []; calls = []
        def sleep(seconds):
            waits.append(seconds); clock[0] += seconds
        async def infer(model, jpeg, settings, path):
            calls.append((model, jpeg, settings))
            value = {'raw': 'calm, piano', 'response': {'raw': 'calm, piano'}, 'attempts': [{'status': 'complete'}]}
            atomic(path, value)
            return value
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cls = pacing_queue(Queue, pacing, {'mock': True})
            q = cls(root, config, 2, wall=lambda: clock[0], sleep=sleep, infer=infer)
            settings = {'timeout_seconds': 5}
            first = q.request({'model': 'mock'}, b'image', settings, 'a')
            q.request({'model': 'mock'}, b'image', settings, 'b')
            self.assertEqual(waits, [5.])
            self.assertEqual(q.request({'model': 'mock'}, b'image', settings, 'a'), first)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], ({'model': 'mock'}, b'image', settings))
            self.assertEqual(read(root/'state.json')['physical_requests'], 2)
            with self.assertRaisesRegex(RuntimeError, 'cap'):
                q.request({'model': 'mock'}, b'image', settings, 'c')
            audit = checked(next((root/'pacing_overrides').glob('*.json')))
            self.assertEqual(audit['original_gemini_config'], config)
            self.assertEqual(audit['effective_gemini_config'], config | {'min_interval_seconds': 5})
            self.assertEqual(config['min_interval_seconds'], 10)

    def test_retry_after_and_existing_wait_remain_effective(self):
        clock = [100.]; waits = []; calls = []
        def sleep(seconds):
            waits.append(seconds); clock[0] += seconds
        async def infer(model, jpeg, settings, path):
            calls.append(1)
            if len(calls) == 1:
                atomic(path, {'attempts': [{'status': 'failed', 'retryable_transport': True, 'http_status': 429}], 'retry_after_seconds': 25})
                raise RuntimeError('mock 429')
            value = {'raw': 'calm, piano', 'response': {'raw': 'calm, piano'}, 'attempts': [{'status': 'complete'}]}
            atomic(path, value); return value
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            atomic(root/'state.json', {'physical_requests': 8, 'not_before': 112.})
            q = pacing_queue(Queue, {'gemini_min_interval_seconds': 5}, {})(root,
                {'min_interval_seconds': 10, 'max_backoff_seconds': 3600, 'retry_budget_seconds_per_item': 7200},
                10, wall=lambda: clock[0], sleep=sleep, infer=infer)
            q.request({'model': 'mock'}, b'image', {'timeout_seconds': 5}, 'a')
            self.assertEqual(waits, [12., 25.])
            self.assertEqual(read(root/'state.json')['physical_requests'], 10)

    def test_invalid_intervals_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'pacing.json'
            for interval in [True, 0, -5, float('inf'), float('nan'), '5']:
                path.write_text(json.dumps({'schema': 'h3_pacing_override_v1', 'gemini_min_interval_seconds': interval, 'reason': 'mock'}))
                with self.assertRaises(ValueError): read_pacing(path)
            path.write_text(json.dumps({'schema': 'h3_pacing_override_v1', 'gemini_min_interval_seconds': 5, 'reason': 'mock'}))
            self.assertEqual(read_pacing(path)['gemini_min_interval_seconds'], 5)


if __name__ == '__main__':
    unittest.main()
