#!/usr/bin/env python3
"""H1 auxiliary performance: read-only by default, Main execution opt-in only."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.h1.common import absolute, atomic, read, python_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group()
    for name in ('preflight','test-mock','extract','sample-only','monitor-main'):
        g.add_argument('--'+name, action='store_true')
    parser.add_argument('--config', default='evaluation/h1/performance/configs/performance_logging.json')
    parser.add_argument('--generation-config', default='evaluation/h1/configs/benchmark.json')
    parser.add_argument('--evaluation-config', default='evaluation/h1/metrics/configs/audio_metrics.json')
    parser.add_argument('--run-root', type=Path, default=ROOT/'outputs/evaluation/h1_multimodal_01/pilot')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--allow-main', action='store_true', help='Read saved Main logs only after explicit user execution')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--execute', action='store_true', help='Required together with --monitor-main; never freezes/re-registers')
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--progress-interval', type=float, default=5.,
                        help='Read-only terminal/file progress polling seconds (default: 5)')
    parser.add_argument('--gemini-queue-config', default='evaluation/h1/performance/configs/gemini_queue.json',
                        help='Operational Gemini pacing/retry config; interval is configured in seconds')
    parser.add_argument('--local-vlm-config', default='evaluation/h1/performance/configs/local_vlm_first5.json',
                        help='Gemma/Qwen original-response archive and first-five policy')
    a = parser.parse_args(argv)
    if not math.isfinite(a.progress_interval) or a.progress_interval <= 0:
        parser.error('--progress-interval must be positive and finite')
    if a.test_mock:
        import unittest
        suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_h1_performance.py')
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if a.monitor_main and not a.execute:
        parser.error('--monitor-main requires --execute; no inference was started')
    if a.execute and not a.monitor_main:
        parser.error('--execute is only valid with --monitor-main')
    c = read(absolute(a.config))
    if c['sample_interval_seconds'] <= 0 or c['query_timeout_seconds'] <= 0:
        raise ValueError('Positive monitor interval and timeout required')
    if a.extract:
        if not a.output:
            parser.error('--extract requires a new --output')
        from evaluation.h1.performance.extraction import extract
        from evaluation.h1.performance.aggregation import aggregate
        s = aggregate(extract(a.run_root, a.allow_main, a.allow_partial), a.output.resolve())
        print(json.dumps({'status':s['status'],'output':str(a.output.resolve())})); return 0
    gc = read(absolute(a.generation_config))
    host = gc['vlm']['ollama_host']
    if a.sample_only:
        if not a.output or a.samples < 1:
            parser.error('--sample-only requires a new --output and --samples >= 1')
        from evaluation.h1.performance.memory import sample, summarize
        a.output.mkdir(parents=True,exist_ok=False)
        values = []
        for i in range(a.samples):
            start = time.perf_counter_ns(); values.append(sample(c,host=host))
            if i+1 < a.samples:
                time.sleep(max(0,c['sample_interval_seconds']-(time.perf_counter_ns()-start)/1e9))
        atomic(a.output/'samples.json',values);atomic(a.output/'summary.json',summarize(values))
        print('Read-only memory sampling complete; no inference:',a.output);return 0
    from evaluation.h1.performance.audit import audit
    if a.monitor_main:
        print('[H1] 事前検証中：登録・モデルSHA・Pilot・Freeze・環境を確認します。', flush=True)
    p = audit(a.generation_config,a.evaluation_config)
    if not a.monitor_main:
        if a.output:
            a.output.mkdir(parents=True,exist_ok=False); atomic(a.output/'preflight.json',p)
        print(json.dumps({k:v for k,v in p.items() if k not in ('generation_sources','evaluation_sources','environment')},indent=2,ensure_ascii=False));return 0
    if p['pending']:
        raise ValueError('Main not started: '+'; '.join(p['pending']))
    if not a.output:
        parser.error('--monitor-main requires a new --output')
    if a.output.resolve().exists():
        raise FileExistsError('New observer output required')
    from evaluation.h1.performance.monitor import watch
    reg=read(absolute(gc['output'])/'registration.json')
    command=[python_path(reg['config']['python']['mrt2']),'-B',str(ROOT/'scripts/h1_multimodal_benchmark.py'),
             '--config',str(absolute(a.generation_config)),'--run-main']
    from evaluation.h1.performance.gemini_queue import validate
    qc=validate(read(absolute(a.gemini_queue_config)))
    from evaluation.h1.performance.local_vlm import validate as validate_local
    lc=validate_local(read(absolute(a.local_vlm_config)))
    if qc['enabled'] or lc['enabled']:
        command=[python_path(reg['config']['python']['mrt2']),'-B',str(ROOT/'scripts/h1_throttled_main.py'),
                 '--execute','--generation-config',str(absolute(a.generation_config)),
                 '--queue-config',str(absolute(a.gemini_queue_config)),
                 '--queue-output',str(a.output.resolve()/'gemini_queue'),
                 '--local-vlm-config',str(absolute(a.local_vlm_config))]
    print('[H1] 事前検証完了。進捗は画面と '+str(a.output.resolve()/'progress.log')+' に出力します。', flush=True)
    result=watch(command,a.output.resolve(),c,host=host,
                 progress_root=absolute(gc['output'])/'main',
                 progress_images=len(reg['dataset']['sets']['main']),progress_interval=a.progress_interval)
    queue_summary=a.output.resolve()/'gemini_queue/summary.json'
    if queue_summary.exists():
        result['gemini_queue']={'summary_path':str(queue_summary),'summary':read(queue_summary),
                                'scope':'explicit Gemini prefetch; API response and pacing waits are separate from cached Main timings'}
        if result['gemini_queue']['summary']['status']=='blocked_invalid_outputs':
            result['status']='blocked_invalid_outputs'
        atomic(a.output.resolve()/'summary.json',result)
    local_summary=a.output.resolve()/'local_vlm/summary.json'
    if local_summary.exists():
        result['local_vlm']={'summary_path':str(local_summary),'summary':read(local_summary),
                             'scope':'Local VLM cache preparation; fresh request times separated from Main cache reuse'}
        atomic(a.output.resolve()/'summary.json',result)
    # Preserve the observer on child failure. Extract completed/partial manifests
    # into a separate output; never alter or repair the original generation.
    root=absolute(gc['output'])/'main'
    if (root/'plan.json').exists():
        print('[H1] 保存済みログから補助性能を集計しています。', flush=True)
        from evaluation.h1.performance.extraction import extract
        from evaluation.h1.performance.aggregation import aggregate
        values=extract(root,allow_main=True,allow_partial=True)
        values['external_memory']=result
        values['gemini_queue']=result.get('gemini_queue')
        values['local_vlm']=result.get('local_vlm')
        for row in values['records']:
            row['gpu_memory']['external_stage_reference']=str(a.output.resolve()/'summary.json')
            row['gpu_memory']['external_stage_scope']='whole worker process/model residency; no per-image or isolated-module attribution'
        aggregate(values,a.output.resolve()/'performance')
    print(json.dumps({'status':result['status'],'exit_code':result['exit_code'],'output':str(a.output.resolve())}));return result['exit_code']


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr);raise SystemExit(1)
