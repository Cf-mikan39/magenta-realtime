#!/usr/bin/env python3
"""AGENTS30 opt-in final H4 diagnostics; no inference without --execute."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    from evaluation.h4_final.protocol import DEFAULT,context,spec
    if not any(x=='--config' or x.startswith('--config=') for x in sys.argv):sys.argv+=['--config',str(DEFAULT)]
    with context():
        if '--compare' in sys.argv or '--verify' in sys.argv:
            import argparse
            import json
            from evaluation.h4_final.review import compare,verify
            parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=DEFAULT)
            group=parser.add_mutually_exclusive_group(required=True);group.add_argument('--compare',action='store_true');group.add_argument('--verify',action='store_true')
            a=parser.parse_args()
            print(json.dumps((compare if a.compare else verify)(spec(a.config)),ensure_ascii=False));return
        from scripts.fixed_h4_realtime_benchmark import main as original_main
        original_main()


if __name__=='__main__':main()
