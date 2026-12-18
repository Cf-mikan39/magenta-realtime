#!/usr/bin/env python3
"""Separate Gemini collection, local six methods, and final H3 aggregation."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from evaluation.h3.common import configuration, DEFAULT, digest
    from evaluation.h3_runtime.staged import execute, options, snapshot
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--gemini-only', action='store_true')
    group.add_argument('--local-only', action='store_true')
    group.add_argument('--finalize', action='store_true')
    parser.add_argument('--target', type=int, choices=(100, 150, 200), required=True)
    parser.add_argument('--interval-seconds', type=float, default=300,
                        help='Minimum delay AFTER each Gemini call; default 300 seconds')
    parser.add_argument('--stop-after-429', type=int, default=3,
                        help='Stop after this many consecutive physical HTTP 429 responses')
    parser.add_argument('--max-gemini-requests', type=int,
                        help='Cumulative physical reservation cap across Test100/150/200, including retries')
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--allow-test', action='store_true')
    parser.add_argument('--allow-gemini', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Read-only plan; no execute also means plan only')
    parser.add_argument('--retry-interrupted-request', help='Exact 64-character key authorizing retry of an unknown interrupted call')
    parser.add_argument('--reset-gemini-wait', action='store_true',
                        help='Explicitly reset old persisted wait after a key/project change; keeps request history')
    args = parser.parse_args()
    if args.retry_interrupted_request and not re.fullmatch(r'[0-9a-f]{64}', args.retry_interrupted_request):
        parser.error('--retry-interrupted-request requires an exact 64-character request key')
    stage = 'gemini' if args.gemini_only else 'local' if args.local_only else 'finalize'
    if stage != 'gemini' and (args.reset_gemini_wait or args.retry_interrupted_request or args.allow_gemini):
        parser.error('Gemini flags require --gemini-only')
    options(args.target, args.interval_seconds, args.stop_after_429)
    c = configuration(args.config)
    plan = snapshot(c, args.target)
    plan.update(stage=stage, interval_seconds=args.interval_seconds if stage == 'gemini' else None,
                stop_after_consecutive_429=args.stop_after_429 if stage == 'gemini' else None,
                cumulative_request_cap=args.max_gemini_requests,
                real_inference=False,
                extension_gate='Previous Test must be complete and satisfy the frozen CI-width/group criterion')
    print('[H3 staged plan] ' + json.dumps(plan, ensure_ascii=False), flush=True)
    if args.dry_run or not args.execute:
        return
    provenance = {'sources': {str(p): digest(p) for p in
                  (Path(__file__), ROOT / 'evaluation/h3_runtime/staged.py',
                   ROOT / 'scripts/run_h3_stability_staged.sh', ROOT / 'scripts/h3_stability_pacing.py')},
                  'target': args.target, 'stage': stage, 'reset_gemini_wait': args.reset_gemini_wait,
                  'retry_interrupted_request': args.retry_interrupted_request,
                  'api_keys_logged': False}
    print(json.dumps(execute(c, args.config.resolve(), stage=stage, target=args.target,
          interval=args.interval_seconds, stop_after=args.stop_after_429, cap=args.max_gemini_requests,
          allow_test=args.allow_test, allow_gemini=args.allow_gemini,
          retry_key=args.retry_interrupted_request, clear_wait=args.reset_gemini_wait,
          provenance=provenance), ensure_ascii=False))


if __name__ == '__main__':
    from evaluation.h3_runtime.staged import QuotaStop
    try:
        main()
    except QuotaStop:
        print('[H3 staged] HTTP 429が連続したため停止しました。保存済み結果を保持しています。'
              'クォータ・キーを確認後、同じコマンドで再開できます。', file=sys.stderr)
        raise SystemExit(75)
    except KeyboardInterrupt:
        print('[H3 staged] 中断しました。保存済み応答と進捗を保持しています。', file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        if isinstance(exc, (ValueError, RuntimeError, FileNotFoundError, BlockingIOError)):
            print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
        else:
            print('H3 staged failed: ' + type(exc).__name__ + '; inspect sanitized worker logs', file=sys.stderr)
        raise SystemExit(1)
