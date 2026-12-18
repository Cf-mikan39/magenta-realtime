"""External observer; child execution remains opt-in and unmodified."""
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from evaluation.h1.common import atomic, digest
from . import memory


def watch(command, output, config, host=None, sample_fn=memory.sample, clock=time.perf_counter_ns,
          progress_root=None, progress_images=625, progress_interval=5.):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic(output / 'observer_config.json', {'config': config, 'command': command,
                                           'implementation_sha256': {str(p): digest(p) for p in Path(__file__).parent.glob('*.py')},
                                           'scope': 'command wall plus sampled external memory; no inference hooks'})
    samples = memory.SummaryAccumulator()
    reporter = None
    if progress_root is not None:
        from .progress import Reporter
        reporter = Reporter(progress_root, output, progress_images, progress_interval)
        reporter.poll(force=True)
    child = None
    stop = threading.Event()
    observer = None
    failures = []
    def take(pid, phase):
        tick, cpu_tick = clock(), time.thread_time_ns()
        try:
            value = sample_fn(config, pid, host)
        except Exception as exc:
            failures.append(type(exc).__name__)
            value = {'monotonic_ns': clock(), 'gpus': None, 'processes': None, 'ollama_models': None,
                     'errors': [{'scope': 'observer', 'type': type(exc).__name__}],
                     'collection_seconds': (clock() - tick) / 1e9,
                     'collector_thread_cpu_seconds': (time.thread_time_ns() - cpu_tick) / 1e9}
        value['phase'] = phase
        return value
    start = clock()
    try:
        baseline = take(None, 'before_child'); samples.add(baseline)
        with (output / 'child.log').open('x', encoding='utf-8') as log, (output / 'samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(baseline, allow_nan=False) + '\n'); stream.flush()
            start = clock()
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            pid = child.pid
            atomic(output / 'started.json', {'child_pid': pid, 'monotonic_ns': start})
            def collect():
                try:
                    while not stop.is_set():
                        tick = clock()
                        value = take(pid, 'child_running_or_exit_race'); samples.add(value)
                        stream.write(json.dumps(value, allow_nan=False) + '\n'); stream.flush()
                        if reporter is not None:
                            reporter.poll()
                        stop.wait(max(0., config['sample_interval_seconds'] - (clock() - tick) / 1e9))
                except Exception as exc:
                    failures.append(type(exc).__name__)
            observer = threading.Thread(target=collect, daemon=True)
            observer.start()
            rc = child.wait()
            observed_wall = (clock() - start) / 1e9
            stop.set(); observer.join()
            if reporter is not None:
                reporter.poll(force=True, exit_code=rc)
        after = take(None, 'after_child'); samples.add(after)
        with (output / 'samples.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(after, allow_nan=False) + '\n')
        summary = samples.summary()
        summary.update(exit_code=rc, child_pid=pid, observed_command_wall_seconds=observed_wall,
                       duration_scope='launch to blocking child.wait return; includes imports/hash checks/load/inference/export/analysis and any Gemini queue pacing/backoff waits, not per-image end-to-end or pure inference',
                       observer_failures=failures,
                       status=('complete_with_observer_errors' if failures else 'complete') if rc == 0 else 'child_failed',
                       sample_interval_seconds=config['sample_interval_seconds'])
        if reporter is not None:
            summary['progress_observer'] = {'interval_seconds': progress_interval,
                'collection_wall_seconds': reporter.collection_seconds, 'errors': reporter.failures,
                'scope': 'Read-only artifact counting; no inference hooks or synchronization'}
        atomic(output / 'summary.json', summary)
        return summary
    except BaseException as exc:
        # Never leave an expensive generator running after monitor failure.
        # Do not kill the model process on telemetry unavailability: sample()
        # encodes those errors. This branch is fatal observer/interruption only.
        stop.set()
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait()
        if observer is not None:
            observer.join()
        atomic(output / 'failure.json', {'status': 'observer_failed', 'exception_type': type(exc).__name__,
                                        'child_exit_code': child.returncode if child else None})
        raise
