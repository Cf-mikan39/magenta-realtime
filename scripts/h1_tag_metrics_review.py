#!/usr/bin/env python3
"""Validation-only AGENTS23 diagnostics. No-argument invocation is preflight."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
    os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    for name in ('preflight','analyze-existing','run-reference-validation','analyze-sensitivity','select-candidate','audit','report','test-mock'):
        group.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.test_mock:
        import unittest
        suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_h1_tag_review.py')
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    from evaluation.h1.tag_review import data,pipeline
    data.OUT.mkdir(parents=True,exist_ok=True)
    with (data.OUT/'review.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.analyze_existing: value=pipeline.analyze_existing()
        elif args.run_reference_validation: value=pipeline.run_calibration()
        elif args.analyze_sensitivity: value=pipeline.run_sensitivity()
        elif args.select_candidate:
            v=pipeline.select_candidate(); value={'status':'candidate_only','sha256':v['sha256'],'recommendations':v['recommendations']}
        elif args.audit: value=pipeline.audit()
        elif args.report:
            from evaluation.h1.tag_review.report import report
            value=report()
        else:
            data.preflight(); value=json.loads((data.OUT/'preflight/summary.json').read_text())
        print(json.dumps(value,ensure_ascii=False,indent=2),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
