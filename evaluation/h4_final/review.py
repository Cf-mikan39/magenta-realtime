"""Read saved events only; missing historical phases remain explicitly unknown."""
from pathlib import Path
from evaluation.h4.common import ROOT,read,atomic,absolute,digest,checked
from evaluation.h4.analysis import events
from scripts.review_h4_seven_results import gaps,lineage


def historical_review(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    root=ROOT/'outputs/evaluation/h4_c_iofix_20261215_04'
    images=checked(root/'selection.json')['rows'];result={}
    for method in ['D3','V1']:
        folder=root/'C'/('main_'+method);rows=events(folder);detail=gaps(rows);trace=lineage(rows,images);losses=[]
        for trial,g in detail.items():
            rs=[r for r in rows if r.get('trial')==trial];start=next(r['t'] for r in rs if r['event']=='trial_begin')
            for loss in g['drops']:
                t=start+loss['offset_s'];near=[]
                for r in rs:
                    if abs(r['t']-t)<5 and r['event'] in ['t1','vlm_response','style_encode','t2_embedding','t2_rvq_t3','audio_write_timeout']:
                        near.append({k:v for k,v in r.items() if k not in ['raw','data']})
                prior=[r for r in rs if r['event']=='vlm_response' and r['t']<t]
                losses.append(loss|{'trial':trial,'nearby_events':near,'previous_vlm_response_seconds_before_loss':t-prior[-1]['t'] if prior else None})
        result[method]={'source_events_sha256':digest(folder/'events.jsonl'),'verified_update_lineages':len(trace),'losses':losses,'gaps':detail,
            'not_recorded':['image save start/end','IPC start/end and worker phase absolute times','FIFO occupancy/wait start','WebSocket actual send begin/end','event-loop heartbeat and stacks','GC timing'],
            'conclusion':'Cause unresolved; generation below 40ms at loss; send stall/FIFO timeout observed, not proof of a specific blocking call'}
    browser=read(root/'C/main_D1/browser_main.json')
    result['D1']={'page_errors':browser['page_errors'],'source_sha256':digest(root/'C/main_D1/browser_main.json'),
        'mechanism':'Old H4 forwards mutable global audioContext after stop/destroy; delayed old-node callback can see null or new context',
        'historical_exception_time_and_stack':'not recorded; reproduce mechanism separately, not a retrospective stack attribution'}
    atomic(output/'historical_review.json',{'source':str(root),'methods':result,'new_inference':False,'new_api_requests':0})
    return result


def verify(s):
    from evaluation.h4_fix.compare import verify_results
    value=verify_results(s);diagnostics=[]
    for case in value['cases']:
        if case['status']!='complete':continue
        folder=Path(case['folder']);path=folder/'diagnostic_events.jsonl'
        with path.open() as f:
            import json
            scope=json.loads(next(f))
        browser=read(folder/'browser_main.json')
        diagnostics.append({'method':case['method'],'trace_scope':scope,'page_errors':browser['page_errors'],'console_errors':browser['console_errors']})
    return value|{'diagnostic_traces':diagnostics}


def compare(s):
    from evaluation.h4_fix.compare import compare as base_compare
    verification=verify(s);result=base_compare(s);root=absolute(s['output']);new=read(root/'comparison/comparison.json')
    parent=read(absolute(s['comparison_parent'])/'comparison/comparison.json');rows={}
    lines=['# AGENTS29とAGENTS30の比較','','診断フック付きの新Run。未測定は0ではない。T5の有効通知の計算式は保持し、終了済みPlayerの通知を別記録にする。','',
        '|方式|版|RTF平均|FIFO Timeout|Frame内部欠番|Underrun|T3 p95 ms|T5 p95 ms|','|---|---|---:|---:|---:|---:|---:|---:|']
    for method in ['D1','D2','D3','D4','V1']:
        rows[method]={'ag29':parent['methods'][method]['after'],'ag30':new['methods'][method]['after']}
        for revision,value in rows[method].items():
            vals=[f"{value['rtf']['mean']:.3f}",str(value['write_timeouts']),str(value['frame_tracking']['sent_internal_gaps']),str(value['worklet_underruns']),f"{value['latency_ms']['rvq_apply_ms']['p95']:.1f}",f"{value['latency_ms']['browser_graph_ms_estimate']['p95']:.1f}"] if value else ['未測定']*6
            lines.append('|'+ '|'.join([method,revision]+vals)+'|')
    atomic(root/'comparison/against_ag29.json',{'parent':s['comparison_parent'],'parent_sha256':digest(absolute(s['comparison_parent'])/'comparison/comparison.json'),'methods':rows,'verification':verification})
    (root/'comparison/against_ag29.md').write_text('\n'.join(lines)+'\n')
    return result|{'ag29_comparison':str(root/'comparison/against_ag29.md')}
