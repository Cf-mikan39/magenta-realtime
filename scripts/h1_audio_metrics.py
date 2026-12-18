#!/usr/bin/env python3
"""Standalone H1 acoustic evaluation; no-argument invocation is a Dry-run."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    from evaluation.h1.metrics.pipeline import DEFAULT, config, preflight, freeze, evaluate, worker, packages
    from evaluation.h1.common import absolute, atomic
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for name in ('preflight', 'dry-run', 'test-mock', 'evaluate-pilot', 'evaluate-pilot-seven', 'evaluate-main', 'aggregate', 'freeze'):
        group.add_argument('--' + name, action='store_true')
    parser.add_argument('--config', default=str(DEFAULT))
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--audit-output', type=Path)
    parser.add_argument('--aggregation-config', type=Path, help='Adopted aggregation settings; saved raw features remain unchanged')
    parser.add_argument('--analysis-name', help='New, non-existing aggregation subdirectory')
    parser.add_argument('--inspect-environment', action='store_true')
    parser.add_argument('--worker', choices=('vggish', 'essentia_tags', 'essentia_va', 'clap_music', 'passt'))
    parser.add_argument('--explicit-evaluation', action='store_true')
    args = parser.parse_args(argv)
    if args.inspect_environment:
        print(json.dumps(packages())); return 0
    if args.test_mock:
        import unittest
        suite = unittest.TestSuite(unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern=pattern)
                                   for pattern in ('test_h1_audio_metrics.py', 'test_h1_common_input.py'))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.worker:
        if not args.explicit_evaluation or not args.run_root:
            parser.error('Worker requires explicit evaluation and registered run root')
        worker(args.run_root.resolve(), args.worker); return 0
    if args.aggregate:
        if not args.run_root:
            parser.error('--aggregate needs --run-root; saved features only')
        from evaluation.h1.metrics.reports import aggregate
        print(aggregate(args.run_root.resolve(), config(args.aggregation_config) if args.aggregation_config else None, args.analysis_name)); return 0
    c = config(args.config)
    if args.freeze:
        print(json.dumps(freeze(c), ensure_ascii=False, indent=2)); return 0
    if args.evaluate_pilot or args.evaluate_pilot_seven or args.evaluate_main:
        result = evaluate(c, 'main' if args.evaluate_main else 'pilot_seven' if args.evaluate_pilot_seven else 'pilot')
        print(json.dumps({'status': result['status'], 'mode': result['mode']}, indent=2)); return 0
    result = preflight(c)
    print(json.dumps({k: v for k, v in result.items() if k != 'contract'}, ensure_ascii=False, indent=2))
    if args.audit_output:
        output = args.audit_output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        atomic(output / 'preflight.json', result)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(type(error).__name__ + ': ' + str(error), file=sys.stderr)
        raise SystemExit(1)
