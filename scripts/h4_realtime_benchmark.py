#!/usr/bin/env python3
"""H4 explicit static/GPU/backend/browser performance measurements."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    from evaluation.h4.common import config,selection,absolute,checked_parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight',action='store_true');p.add_argument('--browser-check',action='store_true')
    p.add_argument('--static',action='store_true');p.add_argument('--server',action='store_true')
    p.add_argument('--backend',action='store_true');p.add_argument('--browser',action='store_true')
    p.add_argument('--aggregate',action='store_true');p.add_argument('--freeze',action='store_true');p.add_argument('--verify',action='store_true')
    p.add_argument('--run-local-pilot',action='store_true');p.add_argument('--run-local-main',action='store_true')
    p.add_argument('--instrumentation-off',action='store_true',help='Explicit MRT2-only observer overhead control; original producer, no frame hooks')
    p.add_argument('--overhead-check',action='store_true')
    p.add_argument('--mock-gemini',action='store_true',help='V1 local pipeline only with saved Validation tags; zero API calls, not API latency')
    p.add_argument('--execute',action='store_true');p.add_argument('--allow-gemini',action='store_true')
    p.add_argument('--max-gemini-requests',type=int);p.add_argument('--method',default='MRT2')
    p.add_argument('--phase',choices=['pilot','main'],default='pilot');p.add_argument('--output',type=Path)
    a=p.parse_args();c=config();r=checked_parent(c)
    if a.mock_gemini:
        if a.method!='V1' or a.phase=='main':p.error('Mock is V1 local-side Pilot/static only')
        c=c|{'mock_gemini':True}
    if a.overhead_check:
        if not a.execute:p.error('--execute required')
        from evaluation.h4.orchestrate import overhead
        print(json.dumps(overhead(c)));return
    if a.instrumentation_off:
        if a.method!='MRT2' or not a.server:p.error('Overhead control is MRT2-only server')
        c=c|{'instrumentation':False}
    if a.run_local_pilot or a.run_local_main:
        if not a.execute:p.error('--execute required')
        from evaluation.h4.orchestrate import run
        print(json.dumps(run(c,'main' if a.run_local_main else 'pilot')));return
    if a.method not in ['MRT2']+c['methods']:p.error('Unknown method')
    if a.method=='V1' and not a.mock_gemini and (a.static or a.server) and (not a.allow_gemini or not a.max_gemini_requests):p.error('Gemini requires --allow-gemini and --max-gemini-requests')
    if a.aggregate:
        from evaluation.h4.analysis import aggregate
        print(json.dumps(aggregate(c)));return
    if a.freeze:
        from evaluation.h4.analysis import freeze
        print(json.dumps(freeze(c)));return
    if a.browser_check:
        import subprocess
        from evaluation.h1.common import python_path
        subprocess.run([python_path(c['python_browser']),'-B','-m','evaluation.h4.browser','check'],cwd=ROOT,check=True);return
    if not any([a.static,a.server,a.backend,a.browser,a.verify]):
        rows=selection(c)
        from evaluation.h4.gpu import GPU
        print(json.dumps({'status':'ready','selection':[r['id'] for r in rows],'gpu':GPU().sample(),'config':c,'gemini_calls':0},indent=2));return
    if a.verify:
        from evaluation.h4.analysis import verify
        print(json.dumps(verify(c)));return
    if not a.execute:p.error('--execute required')
    if a.phase=='main':
        from evaluation.h4.analysis import require_freeze
        require_freeze(c)
    folder=a.output or (absolute(c['output'])/('A' if a.static else 'C')/(a.method+('_mock' if a.mock_gemini else '')))
    folder=folder.resolve();folder.mkdir(parents=True,exist_ok=True)
    if not folder.is_relative_to(absolute(c['output'])):p.error('Use separate H4 output under configured root')
    if a.static:
        if a.method=='MRT2':p.error('Static requires a conditioning method')
        from evaluation.h4.engine import static
        count=c['static_warmup']+3*c['static_repeats']
        print('[H4] Static samples:',count,'new Gemini API requests:',count if a.method=='V1' and not a.mock_gemini else 0,
              'cost estimate requires input-token usage and configured rates:',c['gemini'],flush=True)
        asyncio.run(static(c,a.method,folder,selection(c),allow_gemini=a.allow_gemini,cap=a.max_gemini_requests))
    elif a.server:
        from evaluation.h4.server import application
        import uvicorn
        if a.method=='V1':
            n=int(c[a.phase]['seconds']/c[a.phase]['interval_seconds'])*c[a.phase]['repeats']
            print('[H4 Gemini] Scheduled benchmark requests:',n,'cumulative cap:',a.max_gemini_requests,
                'maximum output tokens per response: 256; input tokens and actual price depend on usage; configured pricing:',c['gemini'],flush=True)
        app=application(c,a.method,folder,allow_gemini=a.allow_gemini,cap=a.max_gemini_requests)
        uvicorn.run(app,host=c['server']['host'],port=c['server']['port'])
    elif a.backend:
        from evaluation.h4.backend import run
        asyncio.run(run(c,a.method,a.phase))
    elif a.browser:
        import subprocess
        from evaluation.h1.common import python_path
        subprocess.run([python_path(c['python_browser']),'-B','-m','evaluation.h4.browser',a.phase,str(folder)],cwd=ROOT,check=True)


if __name__=='__main__':main()
