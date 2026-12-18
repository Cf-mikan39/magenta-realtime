#!/usr/bin/env python3
"""AGENTS20 H1: no-argument Dry-run, explicit inference stages only."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.h1.common import *

DEFAULT=ROOT/'evaluation/h1/configs/benchmark.json'

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group()
    for flag in ('dry-run','preflight','test-mock','smoke-run','run-pilot','run-main','analyze-existing','freeze'):g.add_argument('--'+flag,action='store_true')
    g.add_argument('--aggregate',type=Path,help='Saved WAV/metrics only; no inference')
    p.add_argument('--config',default=str(DEFAULT));p.add_argument('--audit-output',type=Path)
    p.add_argument('--worker',choices=('vlm','project','generate','clap','aggregate'));p.add_argument('--run-root',type=Path)
    p.add_argument('--method',choices=METHODS);p.add_argument('--explicit-real-worker',action='store_true')
    p.add_argument('--inspect-role',choices=('mrt2','projection'))
    p.add_argument('--validation-only',action='store_true',help='Static preparation: do not access raw Test metadata or media')
    a=p.parse_args(argv)
    if a.validation_only and (a.freeze or a.smoke_run or a.run_pilot or a.run_main or a.worker or a.analyze_existing or a.aggregate):
        p.error('--validation-only is for static preflight/dry-run only')
    if a.test_mock:
        import unittest
        suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_h1_benchmark.py')
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    from evaluation.h1.pipeline import config_parts,inspect_role,preflight,registration,run,verify_model_sources
    if a.inspect_role:print(json.dumps(inspect_role(a.inspect_role)));return 0
    if a.worker:
        if not a.explicit_real_worker or not a.run_root:p.error('Internal workers require an explicit execution flag and run root')
        root=a.run_root.resolve();plan=read(root/'plan.json');verify_model_sources(plan)
        role='projection' if a.worker in ('project','clap') else 'mrt2'
        for package,version in plan['environments'][role]['packages'].items():
            import importlib.metadata
            if importlib.metadata.version(package)!=version:raise ValueError('Registered dependency version changed: '+package)
        if a.worker=='vlm':
            from evaluation.h1.conditions import vlm_texts
            vlm_texts(plan,a.method,root)
        elif a.worker=='project':
            from evaluation.h1.conditions import project
            project(plan,a.method,root)
        elif a.worker=='generate':
            from evaluation.h1.runtime import generate
            generate(plan,root)
        elif a.worker=='clap':
            from evaluation.h1.independent import analyze
            analyze(plan,root)
        else:
            from evaluation.h1.analysis import aggregate
            aggregate(root)
        return 0
    if a.aggregate:
        from evaluation.h1.analysis import aggregate
        aggregate(a.aggregate.resolve());return 0
    c=config_parts(absolute(a.config))
    if a.analyze_existing:
        from evaluation.h1.diagnostic import analyze
        analyze(c,absolute(c['diagnostic_output']),absolute(c['diagnostic_report']));return 0
    if a.smoke_run or a.run_pilot or a.run_main:
        run(c,'smoke' if a.smoke_run else 'pilot' if a.run_pilot else 'main');return 0
    print('Static preflight only. No model inference or API requests.',flush=True)
    plan=preflight(c,validation_only=True) if a.validation_only else preflight(c)
    print(json.dumps({'status':'passed_with_pending' if plan['pending'] else 'passed','counts':plan['counts'],
        'dataset':{'main_split':plan['dataset']['main_split'],'main_images':625,'pilot_split':'val','pilot_images':10},
        'pending':plan['pending'],'signature':plan['signature'],'evaluation':plan['evaluation_status']},ensure_ascii=False,indent=2))
    if a.freeze:registration(c,plan)
    if a.audit_output:
        out=a.audit_output.resolve();out.mkdir(parents=True,exist_ok=False);save(out/'preflight.json',plan)
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        # Provider exception messages can contain request credentials/URLs.
        import traceback
        frames=traceback.extract_tb(exc.__traceback__)
        print('H1 failed:',type(exc).__name__,file=sys.stderr)
        for frame in frames:print(frame.filename,frame.lineno,frame.name,file=sys.stderr)
        if frames and str(ROOT/'evaluation/h1') in frames[-1].filename:print(str(exc),file=sys.stderr)
        raise SystemExit(1)
