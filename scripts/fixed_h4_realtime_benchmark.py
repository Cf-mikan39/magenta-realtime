#!/usr/bin/env python3
"""AGENTS29 opt-in H4-C IO revision; no inference without --execute."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    from evaluation.h4_fix.protocol import DEFAULT,spec,config,prepare,preflight,require_freeze,history
    from evaluation.h4_fix.runner import plan,run,inventory
    from evaluation.h4.common import absolute,atomic
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=DEFAULT)
    g=p.add_mutually_exclusive_group(required=True)
    for flag in ['preflight','prepare','dry-run','run-direct','run-gemini','server','verify','compare']:g.add_argument('--'+flag,action='store_true')
    p.add_argument('--method',choices=['MRT2','V1','D1','D2','D3','D4'])
    p.add_argument('--execute',action='store_true');p.add_argument('--allow-gemini',action='store_true')
    p.add_argument('--max-gemini-requests',type=int);p.add_argument('--retry-incomplete',action='store_true')
    p.add_argument('--retry-interrupted-request');p.add_argument('--output',type=Path);p.add_argument('--phase',choices=['main'],default='main')
    a=p.parse_args();s=spec(a.config);c=config(s)
    methods=['V1'] if a.run_gemini else [a.method] if a.method else s['direct_methods']
    if a.run_direct and any(m not in s['direct_methods'] for m in methods):p.error('--run-direct --method must be D1..D4')
    if a.run_gemini and a.method not in [None,'V1']:p.error('--run-gemini method is V1')
    if a.max_gemini_requests is not None and a.max_gemini_requests<=0:p.error('Positive cumulative cap required')
    if a.preflight:print(json.dumps(preflight(s),ensure_ascii=False,indent=2));return
    if a.prepare:print(json.dumps(prepare(s),ensure_ascii=False));return
    if a.dry_run:print(json.dumps(plan(s,methods,a.max_gemini_requests),ensure_ascii=False,indent=2));return
    if a.verify:
        require_freeze(c)
        from evaluation.h4_fix.compare import verify_results
        print(json.dumps(verify_results(s),ensure_ascii=False));return
    if a.compare:
        require_freeze(c)
        from evaluation.h4_fix.compare import compare
        print(json.dumps(compare(s),ensure_ascii=False));return
    if not a.execute:p.error('--execute required; no inference started')
    require_freeze(c)
    if 'V1' in methods and (not a.allow_gemini or a.max_gemini_requests is None):p.error('Gemini requires flag and cumulative cap')
    if 'V1' in methods:
        import os
        if not os.environ.get('GEMINI_API_KEY'):p.error('GEMINI_API_KEY missing')
    print('[H4 fixed plan]',json.dumps(plan(s,methods,a.max_gemini_requests),ensure_ascii=False),flush=True)
    if a.retry_interrupted_request:
        if not a.allow_gemini:p.error('Interrupted Gemini recovery requires --allow-gemini')
        from evaluation.h4_fix.gemini import GeminiIO
        h=history(s);q=GeminiIO(absolute(c['output'])/'gemini',h['count'],h['state_sha256'],a.max_gemini_requests,s['gemini_retry'],{}, {},None)
        try:q.authorize_unknown(a.retry_interrupted_request)
        finally:q.executor.shutdown()
    if a.server:
        if a.method is None:p.error('--server needs --method')
        if a.output is None or a.output.resolve().parent!=absolute(c['output'])/'C':p.error('Server output must be a direct case below the new run C directory')
        if (a.output/'manifest.json').exists() or (a.output/'events.jsonl').exists():p.error('Existing case preserved; choose a fresh case directory')
        from evaluation.h4_fix.runtime import install
        install(c)
        from evaluation.h4.server import application
        import uvicorn
        app=application(c,a.method,a.output,allow_gemini=a.allow_gemini,cap=a.max_gemini_requests)
        uvicorn.run(app,host=c['server']['host'],port=c['server']['port']);return
    print(json.dumps(run(s,methods,a.config.resolve(),allow_gemini=a.allow_gemini,cap=a.max_gemini_requests,retry_incomplete=a.retry_incomplete),ensure_ascii=False))


if __name__=='__main__':main()
