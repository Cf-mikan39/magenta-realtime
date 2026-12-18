"""Synthetic images/records and fake clocks only; no API, model or Test inference."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.h3.common import atomic, checked, publish, read, METHODS
from evaluation.h3.requests import Queue
from evaluation.h3_runtime.staged import (
    QuotaStop, copy_exact, execute, finalize, local_styles, options, prepare,
    quota_queue, reset_wait,
)
from scripts.h3_stability_pacing import pacing_queue


class StagedQueueTests(unittest.TestCase):
    def make_queue(self, root, statuses, *, interval=300, limit=3, cap=30):
        clock = [100.]
        calls, waits = [], []
        outcomes = iter(statuses)
        async def infer(model, jpeg, settings, path):
            status = next(outcomes)
            calls.append(status)
            if status != 200:
                atomic(path, {'attempts': [{'status': 'failed', 'http_status': status,
                                          'retryable_transport': True}], 'retry_after_seconds': 17})
                raise RuntimeError('mock')
            result = {'raw': 'calm, piano', 'response': {'raw': 'calm, piano'},
                      'attempts': [{'status': 'complete'}]}
            atomic(path, result)
            return result
        def sleep(seconds):
            clock[0] += seconds
            waits.append(seconds)
        cls = pacing_queue(quota_queue(Queue, 150, 3810, 2710, limit),
                           {'gemini_min_interval_seconds': interval}, {'synthetic': True})
        q = cls(root, {'min_interval_seconds': 10, 'max_backoff_seconds': 3600,
                       'retry_budget_seconds_per_item': 7200}, cap,
                wall=lambda: clock[0], sleep=sleep, infer=infer)
        return q, clock, calls, waits

    def test_third_429_stops_journalled_and_resume_reuses_success(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q, clock, calls, waits = self.make_queue(root, [429, 429, 429, 200])
            with self.assertRaises(QuotaStop):
                q.request({'model': 'mock'}, b'fake', {'timeout_seconds': 2}, 'a')
            self.assertEqual(calls, [429] * 3)
            state = read(root / 'state.json')
            self.assertEqual(state['physical_requests'], 3)
            self.assertNotIn('in_flight_key', state)
            self.assertEqual(state['not_before'], clock[0] + 1200)
            self.assertEqual(len(list((root / 'attempts/a').glob('*.json'))), 3)
            self.assertFalse((root / 'responses/a.json').exists())
            q.streak = 0  # A resumed command creates a fresh invocation circuit.
            first = q.request({'model': 'mock'}, b'fake', {'timeout_seconds': 2}, 'a')
            self.assertEqual(len(calls), 4)
            self.assertEqual(q.request({'model': 'mock'}, b'fake', {'timeout_seconds': 2}, 'a'), first)
            self.assertEqual(len(calls), 4)
            self.assertEqual(read(root / 'state.json')['physical_requests'], 4)

    def test_success_and_503_break_consecutive_429_streak(self):
        with tempfile.TemporaryDirectory() as td:
            q, _, calls, _ = self.make_queue(Path(td), [429, 429, 200, 429, 503, 429, 200], interval=1)
            q.request({'model': 'mock'}, b'fake', {'timeout_seconds': 2}, 'a')
            q.request({'model': 'mock'}, b'fake', {'timeout_seconds': 2}, 'b')
            self.assertEqual(len(calls), 7)
            self.assertEqual(q.streak, 0)

    def test_one_second_pacing_cap_and_unknown_completion_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q, _, calls, waits = self.make_queue(root, [200, 200], interval=1, cap=2)
            q.request({'model': 'mock'}, b'fake', {'timeout_seconds': 2}, 'a')
            q.request({'model': 'mock'}, b'fake', {'timeout_seconds': 2}, 'b')
            self.assertEqual(waits, [1])
            with self.assertRaisesRegex(RuntimeError, 'cap'):
                q.request({'model': 'mock'}, b'fake', {'timeout_seconds': 2}, 'c')
            self.assertEqual(calls, [200, 200])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            atomic(root / 'state.json', {'physical_requests': 7, 'not_before': 0,
                'in_flight_key': 'x', 'in_flight_journal': str(root / 'attempts/x/000001.json')})
            q, _, calls, _ = self.make_queue(root, [200])
            with self.assertRaisesRegex(RuntimeError, 'unknown completion'):
                q.request({'model': 'mock'}, b'fake', {'timeout_seconds': 2}, 'x')
            self.assertEqual(calls, [])

    def test_explicit_wait_reset_keeps_count_and_rejects_inflight(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            atomic(root / 'state.json', {'physical_requests': 15, 'not_before': 9999})
            reset_wait(root, {'synthetic': True}, wall=lambda: 120)
            self.assertEqual(read(root / 'state.json'), {'physical_requests': 15, 'not_before': 120})
            audit = checked(next((root / 'wait_resets').glob('*.json')))
            self.assertEqual(audit['before']['not_before'], 9999)
            atomic(root / 'state.json', {'physical_requests': 15, 'not_before': 9999, 'in_flight_key': 'x'})
            with self.assertRaisesRegex(ValueError, 'in-flight'):
                reset_wait(root, {}, wall=lambda: 120)


class StageTests(unittest.TestCase):
    def test_invalid_targets_and_controls_rejected(self):
        for target in (0, 149, 250, True):
            with self.assertRaises(ValueError): options(target, 300, 3)
        for interval in (0, -1, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError): options(150, interval, 3)
        for limit in (0, -1, 1.5, True):
            with self.assertRaises(ValueError): options(150, 300, limit)

    def test_copy_preserves_prefix_and_rejects_changed_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, target = root / 'old', root / 'new/cache'
            source.write_bytes(b'original')
            copy_exact(source, target)
            copy_exact(source, target)
            self.assertEqual(target.read_bytes(), b'original')
            target.write_bytes(b'altered')
            with self.assertRaises(ValueError): copy_exact(source, target)

    def test_extension_gate_is_checked_before_images(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c = {'output': str(root), 'extension': {'increment': 50}}
            p = {'fingerprint': 'fake'}
            with patch('evaluation.h3_runtime.staged.checked', return_value={'contract': p, 'pilot_completion_sha': 'sha'}), \
                 patch('evaluation.h3_runtime.staged.contract', return_value=p), \
                 patch('evaluation.h3_runtime.staged.digest', return_value='sha'), \
                 patch('evaluation.h3_runtime.staged.extension_allowed', side_effect=ValueError('CI criterion not met')) as gate, \
                 patch('evaluation.h3.images.generate') as generate:
                with self.assertRaisesRegex(ValueError, 'CI criterion'):
                    prepare(c, 200)
                gate.assert_called_once_with(c, root / 'test150')
                generate.assert_not_called()

    def test_prepare_retains_all_seven_plan_and_exact_parent_prefix(self):
        from evaluation.h3.common import digest
        from evaluation.h3.images import inference_jobs
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c = {'output': str(root), 'extension': {'increment': 50}, 'test_auxiliary_images': 1}
            p = {'fingerprint': 'synthetic-contract'}
            pilot = root / 'pilot/complete.json'
            atomic(pilot, {'synthetic': True})
            publish(root / 'freeze.json', {'contract': p, 'pilot_completion_sha': digest(pilot)})
            images = [{'image_id': str(i), 'augmentation': 'clean', 'severity': 0} for i in range(2)]
            old_jobs = inference_jobs(images[:1], 0)
            parent = root / 'test100'
            publish(parent / 'plan.json', {'contract': p, 'methods': list(METHODS), 'jobs': old_jobs})
            old_pins = {}
            for directory in ('raw', 'styles'):
                for method in METHODS:
                    path = parent / directory / method / (old_jobs[0]['key'] + '.json')
                    publish(path, {'synthetic': [directory, method]})
                    old_pins[path] = digest(path)
            def generate_fake(config, rows, requested, folder):
                return [images[rows[0]['i']]]
            with patch('evaluation.h3_runtime.staged.contract', return_value=p), \
                 patch('evaluation.h3_runtime.staged.extension_allowed', return_value=['fixed CI criterion']), \
                 patch('evaluation.h3_runtime.staged.h1', return_value={}), \
                 patch('evaluation.h3.data.selection', return_value=[{'i': 0}, {'i': 1}]), \
                 patch('evaluation.h3.augmentations.adapter.conditions', return_value=[]), \
                 patch('evaluation.h3.images.generate', side_effect=generate_fake), \
                 patch('evaluation.h3.images.gallery'):
                folder, plan = prepare(c, 150)
                second_folder, second_plan = prepare(c, 150)
            self.assertEqual(second_folder, folder)
            self.assertEqual(second_plan, plan)
            self.assertEqual(plan['methods'], list(METHODS))
            self.assertEqual(plan['jobs'], inference_jobs(images, 0))
            self.assertEqual(plan['extension_reasons'], ['fixed CI criterion'])
            for path, sha in old_pins.items():
                self.assertEqual(digest(path), sha)
                self.assertEqual(digest(folder / path.relative_to(parent)), sha)

    def test_finalization_requires_all_seven_before_launching(self):
        with patch('evaluation.h3_runtime.staged.raw_counts', return_value=dict.fromkeys(METHODS, 0)), \
             patch('evaluation.h3_runtime.staged.launch') as launch_mock:
            with self.assertRaisesRegex(ValueError, 'All seven'):
                finalize({}, 'config', Path('/unused'), {'jobs': [1]})
            launch_mock.assert_not_called()

    def test_local_stage_needs_no_key_or_gemini_queue(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root / 'test150'
            folder.mkdir()
            c = {'output': str(root)}
            plan = {'jobs': [1]}
            fake_h1 = {'config': {'python': {'mrt2': 'cpu', 'projection': 'gpu'}}}
            with patch.dict('os.environ', {}, clear=True), \
                 patch('evaluation.h3_runtime.staged.prepare', return_value=(folder, plan)), \
                 patch('evaluation.h3_runtime.staged.raw_counts', return_value=dict.fromkeys(METHODS, 0)), \
                 patch('evaluation.h3_runtime.staged.digest', return_value='sha'), \
                 patch('evaluation.h3_runtime.staged.h1', return_value=fake_h1), \
                 patch('evaluation.h3_runtime.staged.launch') as launched, \
                 patch('evaluation.h3_runtime.staged.local_styles') as styles, \
                 patch('evaluation.h3.requests.Queue') as queue:
                result = execute(c, Path('config'), stage='local', target=150, interval=300,
                                 stop_after=3, cap=None, allow_test=True, allow_gemini=False)
                self.assertEqual(result['status'], 'stage_complete')
                self.assertEqual([call.args[2] for call in launched.call_args_list],
                                 ['vlm_V2', 'vlm_V3', 'direct_clip', 'direct_imagebind'])
                styles.assert_called_once()
                queue.assert_not_called()

    def test_local_style_view_keeps_canonical_plan_all_seven(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root / 'test150'
            folder.mkdir()
            canonical = {'methods': list(METHODS), 'jobs': [], 'contract': {}}
            publish(folder / 'plan.json', canonical)
            before = (folder / 'plan.json').read_bytes()
            def launch_fake(python, run, worker, config):
                self.assertEqual(worker, 'style')
                self.assertEqual(checked(run / 'plan.json')['methods'], ['V2','V3','D1','D2','D3','D4'])
                self.assertEqual((run / 'raw').resolve(), folder / 'raw')
                publish(run / 'rvq_codebooks.json', {'books': 'synthetic'})
            with patch('evaluation.h3_runtime.staged.h1', return_value={'config': {'python': {'mrt2': 'cpu'}}}), \
                 patch('evaluation.h3_runtime.staged.launch', side_effect=launch_fake):
                local_styles({'output': str(root)}, Path('config'), folder, canonical, 'view')
            self.assertEqual((folder / 'plan.json').read_bytes(), before)
            self.assertEqual(checked(folder / 'rvq_codebooks.json')['books'], 'synthetic')


if __name__ == '__main__':
    unittest.main()
