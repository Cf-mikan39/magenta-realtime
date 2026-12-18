#!/usr/bin/env python3
"""Prepare Gemini/local VLM caches, then launch the frozen H1 Main runner."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--generation-config', required=True)
    p.add_argument('--queue-config', required=True)
    p.add_argument('--queue-output', required=True, type=Path)
    p.add_argument('--local-vlm-config', default='evaluation/h1/performance/configs/local_vlm_first5.json')
    a = p.parse_args(argv)
    if not a.execute:
        p.error('--execute required; no inference started')
    from evaluation.h1.common import absolute, python_path, read
    from evaluation.h1.pipeline import config_parts, registration
    from evaluation.h1.performance.gemini_queue import prefetch, validate
    config = config_parts(absolute(a.generation_config))
    if not (config['vlm']['external_api_approved'] or os.environ.get('H1_ALLOW_GEMINI') == '1') or not os.environ.get('GEMINI_API_KEY'):
        raise ValueError('Gemini key/usage acknowledgement missing; values are never logged')
    # Require an existing registration. This launcher must never create one.
    root = absolute(config['output'])
    if not (root/'registration.json').is_file() or (root/'main').exists():
        raise ValueError('Existing registration and unused Main path required')
    reg = registration(config)
    queue_config = validate(read(absolute(a.queue_config)))
    if queue_config['enabled']:
        prefetch(reg, a.queue_output, queue_config)
    from evaluation.h1.performance.local_vlm import prefetch as prefetch_local, validate as validate_local
    local_config = validate_local(read(absolute(a.local_vlm_config)))
    if local_config['enabled']:
        prefetch_local(reg, a.queue_output.parent/'local_vlm', absolute(a.local_vlm_config))
    from evaluation.h1.performance.tag_policy import verify_amendments
    verify_amendments(reg)
    command = [python_path(reg['config']['python']['mrt2']), '-B', str(ROOT/'scripts/h1_multimodal_benchmark.py'),
               '--config', str(absolute(a.generation_config)), '--run-main']
    return subprocess.run(command).returncode


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Never print raw provider exception messages/URLs/credentials.
        print('Throttled Main failed: '+type(exc).__name__, file=sys.stderr)
        if isinstance(exc, (ValueError, RuntimeError)):
            print(str(exc), file=sys.stderr)
        raise SystemExit(1)
