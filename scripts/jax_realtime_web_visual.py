#!/usr/bin/env python3
"""Normal WebUI with VLM3 + trained Projection4 (Gemma default)."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Torch encoder and JAX intentionally share this server's GPU. Avoid reserving
# all free memory before the selected image encoder has a chance to load.
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')


def main():
    from magenta_rt.webui.app import runtime
    from magenta_rt.webui.config import DEFAULT
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--visual-config', type=Path, default=DEFAULT)
    args, _ = pre.parse_known_args()
    server = runtime(args.visual_config)
    original_parser = server.make_parser

    def parser():
        value = original_parser()
        value.add_argument('--visual-config', type=Path, default=DEFAULT,
                           help='Server-owned model paths, checkpoints and timeouts')
        return value

    server.make_parser = parser
    server.main()


if __name__ == '__main__':
    main()
