"""Operational stages for the unchanged frozen H3 experiment."""
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid

from evaluation.h3.common import (
    METHODS, ROOT, absolute, atomic, checked, digest, h1, identity, publish, read,
)
from evaluation.h3.pipeline import LOCAL, extension_allowed, launch, verify_run
from evaluation.h3.protocol import contract


class QuotaStop(BaseException):
    """Exit after the current journal and scheduler state have been saved."""


def options(target, interval, stop_after):
    if isinstance(target, bool) or target not in (100, 150, 200):
        raise ValueError('Target must be 100, 150 or 200')
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
        raise ValueError('Interval must be positive finite seconds')
    if isinstance(stop_after, bool) or not isinstance(stop_after, int) or stop_after <= 0:
        raise ValueError('Consecutive 429 limit must be a positive integer')


def copy_exact(source, target):
    source, target = Path(source), Path(target)
    if target.exists():
        if digest(target) != digest(source):
            raise ValueError('Extension cache differs: ' + str(target))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name('.copy_' + uuid.uuid4().hex)
    try:
        shutil.copyfile(source, temp)
        os.link(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def snapshot(c, target):
    root = absolute(c['output'])
    folder = root / ('test' + str(target))
    state = root / 'gemini_queue/state.json'
    count = target * 22 + c['test_auxiliary_images'] * 51
    return {
        'target': 'test' + str(target), 'images': target, 'jobs_per_method': count,
        'output': str(folder), 'canonical_methods': list(METHODS),
        'saved_raw_file_counts': {m: len(list((folder / 'raw' / m).glob('*.json'))) for m in METHODS},
        'saved_style_file_counts': {m: len(list((folder / 'styles' / m).glob('*.json'))) for m in METHODS},
        'gemini_cumulative_reserved': read(state).get('physical_requests', 0) if state.exists() else 0,
        'complete': (folder / 'complete.json').exists(),
        'count_scope': 'Current target files only, before parent-prefix copy; counts are not signature verification',
    }


def prepare(c, target):
    """Publish the exact original all-seven plan and verified prefix caches."""
    from evaluation.h3.data import selection
    from evaluation.h3.images import generate, inference_jobs, gallery
    from evaluation.h3.augmentations.adapter import conditions
    root = absolute(c['output'])
    print('[H3 staged] test%d verifying frozen contract and parent completion' % target, flush=True)
    frozen = checked(root / 'freeze.json')
    p = contract(c)
    if frozen['contract'] != p:
        raise ValueError('H3 freeze differs; never auto-refreeze')
    if digest(root / 'pilot/complete.json') != frozen['pilot_completion_sha']:
        raise ValueError('Frozen Pilot changed')
    previous = root / ('test' + str(target - c['extension']['increment'])) if target > 100 else None
    reasons = extension_allowed(c, previous) if previous else []
    ordered = selection(c, h1(c))
    images = []
    for i, row in enumerate(ordered[:target]):
        requested = conditions(c, 'primary')
        if i < c['test_auxiliary_images']:
            requested += conditions(c, 'auxiliary', include_clean=False)
        images += generate(c, [row], requested, root / 'test_images')
        if i % 10 == 0 or i + 1 == target:
            print('[H3 staged] preparing test%d images %d/%d' % (target, i + 1, target), flush=True)
    jobs = inference_jobs(images, 0)
    folder = root / ('test' + str(target))
    folder.mkdir(exist_ok=True)
    plan = {
        'contract': p, 'mode': 'test', 'methods': list(METHODS), 'jobs': jobs,
        'test_count': target, 'extension_reasons': reasons,
        'previous_run': str(previous) if previous else None,
        'no_mrt2_generation': True,
        'gemini_scheduler': '10s H3 queue, outside original H1 settings',
    }
    publish(folder / 'plan.json', plan)
    if (folder / 'complete.json').exists():
        verify_run(folder)
        return folder, plan
    gallery(images, folder / 'images.html')
    if previous:
        old = checked(previous / 'plan.json')
        if old['contract'] != p or old['methods'] != list(METHODS):
            raise ValueError('Extension parent differs')
        old_jobs = {j['key']: j for j in old['jobs']}
        new_jobs = {j['key']: j for j in jobs}
        if any(new_jobs.get(key) != job for key, job in old_jobs.items()):
            raise ValueError('Extension changes previously evaluated jobs')
        for directory in ('raw', 'styles'):
            for method in METHODS:
                print('[H3 staged] test%d reusing %s %s prefix (%d records)' %
                      (target, directory, method, len(old_jobs)), flush=True)
                for key in old_jobs:
                    copy_exact(previous / directory / method / (key + '.json'),
                               folder / directory / method / (key + '.json'))
    return folder, checked(folder / 'plan.json')


def raw_counts(folder, plan):
    from evaluation.h3.adapters import raw_path, validate_raw
    counts = {}
    expected = {j['key'] + '.json' for j in plan['jobs']}
    for method in METHODS:
        print('[H3 staged] verifying saved raw records: ' + method, flush=True)
        directory = folder / 'raw' / method
        if {p.name for p in directory.glob('*.json')} - expected:
            raise ValueError('Unexpected raw records: ' + method)
        counts[method] = 0
        for job in plan['jobs']:
            path = raw_path(folder, method, job)
            if path.exists():
                validate_raw(checked(path), method, job)
                counts[method] += 1
    return counts


def reset_wait(root, provenance, *, wall=time.time):
    """Explicit operational reset, preserving reservations and attempt history."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / 'state.json'
        if not path.exists():
            return
        before = read(path)
        if before.get('in_flight_key'):
            raise ValueError('Resolve the in-flight request before resetting wait')
        after = {**before, 'not_before': wall()}
        audit = root / 'wait_resets' / (uuid.uuid4().hex + '.json')
        publish(audit, {'event': 'explicit_wait_reset', 'before': before,
                        'after': after, 'provenance': provenance,
                        'reason': 'User explicitly requested --reset-gemini-wait; no reservation/history reset'})
        atomic(path, after)
        print('[H3 staged] previous wait reset; request counts preserved', flush=True)


def quota_queue(base, target, total, completed, limit, progress=None):
    """Count consecutive physical HTTP 429s within this invocation only."""
    class LimitedQueue(base):
        def __init__(self, *args, **kwargs):
            self.streak = 0
            self.completed = completed
            super().__init__(*args, **kwargs)

        def event(self, event, **fields):
            super().event(event, target='test' + str(target), **fields)
            if event == 'retryable_failure' and fields.get('http_status') == 429:
                self.streak += 1
                if self.streak >= limit:
                    super().event('consecutive_429_stop', target='test' + str(target),
                                  consecutive_429=self.streak, limit=limit,
                                  resume='Same command after checking quota/key; saved responses retained')
                    # Queue.request's finally still persists Retry-After/backoff
                    # and clears its journalled in-flight marker before exit.
                    raise QuotaStop('Consecutive HTTP 429 limit reached')
            elif event in ('retryable_failure', 'nonretryable_failure', 'request_complete'):
                self.streak = 0
        def request(self, model, jpeg, settings, key):
            result = super().request(model, jpeg, settings, key)
            # Include recovered queue responses too. The current response has
            # been saved; its raw record is published by vlm_worker on return.
            self.completed = progress() + 1 if progress else self.completed + 1
            print('[H3 staged] test%d Gemini collected %d/%d (%.1f%%)' %
                  (target, self.completed, total, 100 * self.completed / total), flush=True)
            return result
    return LimitedQueue


def local_styles(c, config_path, folder, plan, invocation):
    """Run frozen style worker on a recorded local-only view of the same jobs."""
    view = absolute(c['output']) / 'staged_worker_views' / invocation
    view.mkdir(parents=True)
    publish(view / 'plan.json', {**plan, 'methods': list(LOCAL)})
    for directory in ('raw', 'styles'):
        (folder / directory).mkdir(exist_ok=True)
        (view / directory).symlink_to(folder / directory, target_is_directory=True)
    launch(h1(c)['config']['python']['mrt2'], view, 'style', config_path)
    copy_exact(view / 'rvq_codebooks.json', folder / 'rvq_codebooks.json')


def finalize(c, config_path, folder, plan):
    counts = raw_counts(folder, plan)
    if any(v != len(plan['jobs']) for v in counts.values()):
        raise ValueError('All seven raw stages must finish before finalization: ' + json.dumps(counts))
    launch(h1(c)['config']['python']['mrt2'], folder, 'style', config_path)
    if not (folder / 'report_stage.json').exists():
        launch(c['python_report'], folder, 'report', config_path)
    report = checked(folder / 'report_stage.json')
    out = Path(report['analysis'])
    if digest(out / 'results.json') != report['results_sha']:
        raise ValueError('Existing report changed')
    completion = {
        'status': 'complete', 'contract_fingerprint': plan['contract']['fingerprint'],
        'methods': list(METHODS), 'jobs_per_method': len(plan['jobs']), 'analysis': str(out),
        'gemini_actual_requests_in_assistant_pilot': None,
        'files': {str(f.relative_to(folder)): digest(f) for f in folder.rglob('*')
                  if f.is_file() and 'logs' not in f.relative_to(folder).parts and f != folder / 'complete.json'},
    }
    publish(folder / 'complete.json', completion)
    return verify_run(folder)


def execute(c, config_path, *, stage, target, interval, stop_after, cap,
            allow_test, allow_gemini, retry_key=None, clear_wait=False, provenance=None):
    options(target, interval, stop_after)
    if not allow_test:
        raise ValueError('Real Test execution requires --allow-test')
    if stage not in ('gemini', 'local', 'finalize'):
        raise ValueError('Unknown stage')
    if stage == 'gemini' and (not allow_gemini or not os.environ.get('GEMINI_API_KEY') or
                              isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0):
        raise ValueError('Gemini requires GEMINI_API_KEY, --allow-gemini and a positive cumulative request cap')
    root = absolute(c['output'])
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder, plan = prepare(c, target)
        if (folder / 'complete.json').exists():
            return {'status': 'already_complete', 'target': 'test' + str(target)}
        before = raw_counts(folder, plan)
        invocation = uuid.uuid4().hex
        audit_path = folder / 'logs/staged' / (invocation + '.json')
        audit = {'target': 'test' + str(target), 'stage': stage, 'started_unix': time.time(),
                 'before': before, 'interval_seconds': interval if stage == 'gemini' else None,
                 'consecutive_429_limit': stop_after if stage == 'gemini' else None,
                 'cumulative_request_cap': cap, 'provenance': provenance or {},
                 'plan_sha256': digest(folder / 'plan.json'), 'status': 'running',
                 'scope': 'Operational stage only; unchanged all-seven canonical plan and payload'}
        atomic(audit_path, audit)
        print('[H3 staged] ' + json.dumps({'target': 'test' + str(target), 'stage': stage,
              'jobs_per_method': len(plan['jobs']), 'verified_raw_reused': before,
              'pending': {m: len(plan['jobs']) - before[m] for m in METHODS}}, ensure_ascii=False), flush=True)
        try:
            r = h1(c)
            if stage == 'gemini':
                from evaluation.h3.requests import Queue
                from evaluation.h3.adapters import vlm_worker
                from scripts.h3_stability_pacing import pacing_queue, authorize_interrupted
                queue_root = root / 'gemini_queue'
                queue_root.mkdir(exist_ok=True)
                if retry_key:
                    authorize_interrupted(queue_root, retry_key, provenance)
                if clear_wait:
                    reset_wait(queue_root, provenance)
                base = quota_queue(Queue, target, len(plan['jobs']), before['V1'], stop_after,
                                   progress=lambda: len(list((folder / 'raw/V1').glob('*.json'))))
                cls = pacing_queue(base, {'gemini_min_interval_seconds': interval,
                                         'reason': 'Explicit staged collection CLI interval'}, provenance)
                queue = cls(queue_root, c['gemini'], cap)
                vlm_worker(folder, 'V1', queue)
            elif stage == 'local':
                for method in ('V2', 'V3'):
                    launch(r['config']['python']['mrt2'], folder, 'vlm_' + method, config_path)
                for kind in ('clip', 'imagebind'):
                    launch(r['config']['python']['projection'], folder, 'direct_' + kind, config_path)
                local_styles(c, config_path, folder, plan, invocation)
            else:
                finalize(c, config_path, folder, plan)
            audit['status'] = 'stage_complete'
        except QuotaStop:
            audit['status'] = 'stopped_after_consecutive_429'
            raise
        except KeyboardInterrupt:
            audit['status'] = 'interrupted'
            raise
        except Exception as exc:
            audit['status'] = 'failed'
            audit['exception_type'] = type(exc).__name__
            raise
        finally:
            audit['finished_unix'] = time.time()
            state = root / 'gemini_queue/state.json'
            audit['gemini_state_after'] = read(state) if state.exists() else None
            atomic(audit_path, audit)
        return {'status': audit['status'], 'target': 'test' + str(target), 'stage': stage,
                'output': str(folder), 'next': 'Complete; inspect saved analysis' if stage == 'finalize'
                else 'Run remaining stage(s), then --finalize'}
