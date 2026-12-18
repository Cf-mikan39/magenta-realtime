"""Read-only progress tests using synthetic artifacts and a harmless child."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from evaluation.h1.common import atomic, read
from evaluation.h1.performance.progress import Reporter, snapshot
from evaluation.h1.performance.monitor import watch


class ArtifactProgress(unittest.TestCase):
    def test_counts_manifests_not_attempts_or_incomplete_wavs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)/'main'; observer = Path(td)/'observer'
            atomic(root/'conditions/V2/one.json', {'status': 'complete'})
            atomic(root/'conditions/V2/one_attempts.json', {'attempts': []})
            atomic(root/'embeddings/D1/one.json', {'status': 'complete'})
            atomic(root/'audio/one.json', {'status': 'complete'})
            (root/'audio/incomplete.wav').write_bytes(b'placeholder')
            (root/'conditions/V2/tmp-partial').write_text('incomplete')
            (root/'logs').mkdir(); (root/'logs/vlm_V2.log').touch()
            s = snapshot(root, observer, 2)
            self.assertEqual(s['conditions']['V2'], 1)
            self.assertEqual(s['condition_files'], 2)
            self.assertEqual(s['audio_files'], 1)
            self.assertEqual(s['expected_audio_files'], 14)
            self.assertAlmostEqual(s['audio_percent'], 100/14)
            self.assertEqual((s['stage'], s['method']), ('vlm', 'V2'))

    def test_queue_before_main_then_generation_and_completion(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)/'main'; observer = Path(td)/'observer'
            atomic(observer/'gemini_queue/summary.json', {'status': 'complete', 'completed': 2})
            self.assertEqual(snapshot(root, observer, 2)['stage'], 'gemini_queue')
            (root/'logs').mkdir(parents=True)
            (root/'logs/generate_None.log').touch()
            self.assertEqual(snapshot(root, observer, 2)['stage'], 'generate')
            atomic(root/'summary.json', {'status': 'complete'})
            self.assertEqual(snapshot(root, observer, 2)['stage'], 'complete')

    def test_local_prefill_progress_is_visible_before_main_exists(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)/'main'; observer = Path(td)/'observer'
            atomic(observer/'gemini_queue/summary.json', {'status': 'complete', 'completed': 2})
            atomic(observer/'local_vlm/progress.json', {'method': 'V2', 'completed': 1, 'total': 2})
            atomic(observer/'local_vlm/conditions/V2/one.json', {'status': 'complete'})
            s = snapshot(root, observer, 2)
            self.assertEqual((s['stage'], s['method']), ('local_vlm', 'V2'))
            self.assertEqual(s['conditions']['V1'], 2)
            self.assertEqual(s['conditions']['V2'], 1)
            self.assertFalse(root.exists())

    def test_terminal_and_persistent_logs_with_heartbeat(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)/'main'; observer = Path(td)/'observer'; observer.mkdir()
            now = [0.]; emitted = []
            reporter = Reporter(root, observer, 2, interval=5, clock=lambda:now[0],
                                emit=lambda text, **kwargs:emitted.append(text))
            reporter.poll(); self.assertEqual(len(emitted), 1)
            now[0] = 5.; reporter.poll(); self.assertEqual(len(emitted), 1)
            now[0] = 31.; reporter.poll(); self.assertEqual(len(emitted), 2)
            atomic(root/'audio/one.json', {'status': 'complete'})
            now[0] = 36.; reporter.poll(); self.assertEqual(len(emitted), 3)
            self.assertIn('保存済み音楽 1/14', emitted[-1])
            self.assertEqual(read(observer/'progress.json')['audio_files'], 1)
            self.assertEqual((observer/'progress.log').read_text().splitlines(), emitted)
            self.assertEqual(len((observer/'progress.jsonl').read_text().splitlines()), 3)

    def test_progress_failure_is_nonfatal_and_sanitized(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td); emitted = []
            reporter = Reporter(output/'main', output, 2, emit=lambda text, **kwargs:emitted.append(text))
            with patch('evaluation.h1.performance.progress.snapshot', side_effect=OSError('sensitive text must not print')):
                reporter.poll(force=True)
            self.assertEqual(reporter.failures, 1)
            self.assertNotIn('sensitive text', emitted[0])

    def test_monitor_displays_final_status_without_modifying_child_log(self):
        def fake(*args):
            return {'gpus': [], 'processes': [], 'ollama_models': [], 'collection_seconds': .001,
                    'collector_thread_cpu_seconds': .001}
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()) as terminal:
            output = Path(td)/'observer'
            result = watch([sys.executable, '-B', '-c', 'print("synthetic child")'], output,
                           {'sample_interval_seconds': .01}, sample_fn=fake,
                           progress_root=Path(td)/'main', progress_images=2, progress_interval=.01)
            self.assertEqual(result['exit_code'], 0)
            self.assertIn('実行終了 code=0', terminal.getvalue())
            self.assertEqual((output/'child.log').read_text(), 'synthetic child\n')
            self.assertEqual(read(output/'progress.json')['execution_status'], 'complete')
            self.assertIn('progress_observer', result)

    def test_cli_rejects_invalid_interval_before_audit(self):
        from scripts.h1_performance_check import main
        with patch('evaluation.h1.performance.audit.audit', side_effect=AssertionError('No audit needed')):
            for value in ('0', '-1', 'nan', 'inf'):
                with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(['--monitor-main', '--execute', '--progress-interval', value])


if __name__ == '__main__': unittest.main()
