#!/usr/bin/env python3
"""Audited scheduling override for H3; preserve the original frozen sources."""
import argparse
import fcntl
import importlib.util
import json
import math
from pathlib import Path
import re
import signal
import sys
import time
import uuid
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT = ROOT / 'evaluation/h3_runtime/gemini_pacing.json'


def read_pacing(path):
    value = json.loads(Path(path).read_text())
    if set(value) != {'schema', 'gemini_min_interval_seconds', 'reason'} or value['schema'] != 'h3_pacing_override_v1':
        raise ValueError('Unsupported pacing configuration')
    interval = value['gemini_min_interval_seconds']
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
        raise ValueError('Gemini interval must be positive and finite')
    if not isinstance(value['reason'], str) or not value['reason'].strip():
        raise ValueError('Scheduling amendment reason required')
    return value


def authorize_interrupted(root, key, provenance):
    """Explicitly record one unknown outcome before permitting a replacement call."""
    from evaluation.h3.common import atomic, read, publish
    root = Path(root)
    with (root/'.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_path = root/'state.json'
        state = read(state_path) if state_path.exists() else {}
        if state.get('in_flight_key') != key:
            return
        path = Path(state['in_flight_journal'])
        if path.parent.resolve() != (root/'attempts'/key).resolve():
            raise ValueError('Interrupted attempt path differs from queue/key')
        # The original Queue already recovers completed responses and journals.
        if path.exists() or (root/'responses'/(key+'.json')).exists():
            return
        audit = root/'interrupted_requests'/(key+'_'+uuid.uuid4().hex+'.json')
        publish(audit, {'event': 'authorized_unknown_request_retry', 'unix': time.time(),
            'key': key, 'before': state, 'provenance': provenance,
            'authorization': '--retry-interrupted-request '+key,
            'outcome': 'Unknown: request reserved/sent but no response or attempt journal saved.',
            'duplicate_accounting_possible': True,
            'policy': 'Preserve original physical reservation; next call consumes another request. No output selection.'})
        atomic(path, {'attempts': [{'status': 'interrupted_unknown',
            'exception_type': 'InterruptedBeforeJournal', 'retryable_transport': False,
            'duplicate_accounting_possible': True}], 'recovery_audit': str(audit)})
        after = dict(state)
        after.pop('in_flight_key', None); after.pop('in_flight_journal', None)
        atomic(state_path, after)
        print('[H3 pacing] Interrupted request retry authorized; original reservation preserved. Audit: '+str(audit), flush=True)


def pacing_queue(base, pacing, provenance, interrupted_key=None):
    """Keep inference, cache identities, cumulative caps and Retry-After intact."""
    class PacedQueue(base):
        def __init__(self, root, config, cap, **kwargs):
            actual = dict(config, min_interval_seconds=pacing['gemini_min_interval_seconds'])
            super().__init__(root, actual, cap, **kwargs)
            from evaluation.h3.common import publish, digest
            parent = Path(root).parent / 'freeze.json'
            audit = Path(root) / 'pacing_overrides' / (uuid.uuid4().hex + '.json')
            publish(audit, {
                'event': 'scheduling_amendment', 'unix': time.time(),
                'original_gemini_config': config, 'effective_gemini_config': actual,
                'pacing': pacing, 'provenance': provenance,
                'parent_freeze_sha256': digest(parent) if parent.exists() else None,
                'request_cap': cap,
                'scope': 'Scheduling only; original freeze/plan retained. Inference payload, response selection, cache keys and evaluated cohort unchanged.',
                'existing_not_before': 'Preserved; no automatic reset of provider or retry waits.'
            })
            self.event('pacing_override', min_interval_seconds=actual['min_interval_seconds'],
                       original_min_interval_seconds=config['min_interval_seconds'], audit=str(audit))

        def request(self, model, jpeg, settings, key):
            if key == interrupted_key:
                authorize_interrupted(self.root, key, provenance)
            from evaluation.h3.common import read
            pending = [False]
            original_sleep = self.sleep
            def on_interrupt(signum, frame):
                if pending[0]:
                    raise KeyboardInterrupt
                state_path = self.root/'state.json'
                state = read(state_path) if state_path.exists() else {}
                if not state.get('in_flight_key'):
                    raise KeyboardInterrupt
                pending[0] = True
                print('[H3 pacing] Stop requested; waiting for the current API attempt to save its response/journal. Press Ctrl+C again only to force interruption.', flush=True)
            def safe_sleep(seconds):
                if pending[0]:
                    raise KeyboardInterrupt
                original_sleep(seconds)
            previous = signal.signal(signal.SIGINT, on_interrupt)
            try:
                with patch.object(self, 'sleep', safe_sleep):
                    result = super().request(model, jpeg, settings, key)
                if pending[0]:
                    raise KeyboardInterrupt
                return result
            finally:
                signal.signal(signal.SIGINT, previous)
    return PacedQueue


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--pacing-config', type=Path, default=DEFAULT)
    parser.add_argument('--retry-interrupted-request', help='Explicit request key whose unknown interrupted outcome may be retried (can count twice at provider).')
    args, forwarded = parser.parse_known_args()
    if args.retry_interrupted_request and not re.fullmatch(r'[0-9a-f]{64}', args.retry_interrupted_request):
        raise ValueError('--retry-interrupted-request requires the exact 64-character request key')
    path = args.pacing_config.resolve()
    pacing = read_pacing(path)
    from evaluation.h3 import requests
    from evaluation.h3.common import digest
    provenance = {str(p): digest(p) for p in [path, Path(__file__), ROOT/'scripts/run_h3_stability_with_pacing.sh']}
    print('[H3 pacing] ' + json.dumps({'effective_min_interval_seconds': pacing['gemini_min_interval_seconds'],
          'config': str(path), 'frozen_contract': 'preserved; operational override recorded when Gemini queue starts'}), flush=True)
    spec = importlib.util.spec_from_file_location('h3_original_cli', ROOT/'scripts/h3_stability_benchmark.py')
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    with patch.object(requests, 'Queue', pacing_queue(requests.Queue, pacing, provenance, args.retry_interrupted_request)), \
         patch.object(sys, 'argv', [str(ROOT/'scripts/h3_stability_benchmark.py'), *forwarded]):
        cli.main()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('[H3 pacing] Interrupted; saved responses preserved.', file=sys.stderr)
        raise SystemExit(130)
    except Exception as e:
        if isinstance(e, (ValueError, FileNotFoundError, RuntimeError, BlockingIOError)):
            print(type(e).__name__ + ': ' + str(e), file=sys.stderr)
        else:
            print('H3 failed: ' + type(e).__name__ + '; inspect worker log', file=sys.stderr)
        raise SystemExit(1)
