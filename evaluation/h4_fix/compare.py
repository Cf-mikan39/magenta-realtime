"""Saved-only before/after comparison; incomplete runs never become zeros."""
import csv
from pathlib import Path
from evaluation.h4.common import absolute,checked,read,atomic,digest,ROOT
from evaluation.h4.analysis import events,trial_summary,gpu_summary
from scripts.review_h4_seven_results import pooled
from .protocol import config,require_freeze
from .runner import inventory


def verify_results(s):
    c=config(s);freeze=require_freeze(c);cases=inventory(s);root=absolute(c['output']);details=[]
    for case in cases:
        folder=Path(case['folder']);manifest=checked(folder/'manifest.json') if (folder/'manifest.json').exists() else None
        if manifest:
            if manifest['config']!=c:raise ValueError('Case config differs')
            for path,sha in manifest['sources'].items():
                if digest(folder/'source_snapshot'/sha)!=sha:raise ValueError('Case source snapshot changed')
            parent=read(absolute(c['parent']))
            if manifest['models']!=parent['models'] or manifest['generation']!=parent['config']['generation']:raise ValueError('Inference conditions changed')
        rows=events(folder);trials={}
        if case['status']=='complete':
            if manifest is None:raise ValueError('Complete case without manifest')
            begins=[r for r in rows if r['event']=='trial_begin'];ends=[r for r in rows if r['event']=='trial_end']
            if len(begins)!=2 or len(ends)!=2 or any(r['options']!=c['main'] for r in begins):raise ValueError('Main schedule incomplete/changed')
            for t in ['main_0','main_1']:
                trials[t]=trial_summary([r for r in rows if r.get('trial')==t])
                if trials[t]['state_initializations']!=1:raise ValueError('Unexpected audio state reset')
        details.append({'method':case['method'],'folder':case['folder'],'status':case['status'],'trials':trials})
    api={'new_reserved_requests':0,'pending':None,'completed':0,'failed':0,'explicit_recoveries':0}
    state_path=root/'gemini/state.json'
    if state_path.exists():
        state=read(state_path);h=freeze['history']
        if state['parent_count']!=h['count'] or state['parent_state_sha256']!=h['state_sha256']:raise ValueError('Gemini history link changed')
        api['new_reserved_requests']=state['physical_requests'];api['pending']=state['pending']
        records=[read(p) for p in (root/'gemini/reservations').glob('*.json')]
        numbers={r['number'] for r in records};recoveries=[read(p) for p in (root/'gemini/recoveries').glob('*.json')]
        for r in recoveries:numbers.add(r['request']['number'])
        if state['pending']:numbers.add(state['pending']['number'])
        if numbers!=set(range(1,state['physical_requests']+1)):raise ValueError('Gemini reservation history has a gap')
        for r in records:
            if r['status'] in ['complete','failed']:
                path=root/'gemini/attempts'/(str(r['number']).zfill(8)+'.json')
                if digest(path)!=r['attempt_sha256']:raise ValueError('Gemini attempt journal changed')
                api['completed' if r['status']=='complete' else 'failed']+=1
        api['explicit_recoveries']=len(recoveries);api['cumulative_reserved']=h['count']+state['physical_requests']
    return {'status':'prepared_no_measurements' if not cases else 'verified','protected_files':len(freeze['protected']),'cases':details,'gemini_audit':api,'real_inference':False}


def compare(s):
    verification=verify_results(s);root=absolute(s['output']);base=read(ROOT/'outputs/evaluation/h4_review_20261215_01/review.json')
    result={'schema':'h4_io_fix_comparison_v1','status':'awaiting_user_run','baseline':s['baseline'],'after':s['output'],
        'verification':verification,'methods':{},'baseline_review_sha256':digest(ROOT/'outputs/evaluation/h4_review_20261215_01/review.json')}
    rows=[]
    for m in ['D1','D2','D3','D4','V1']:
        candidates=[x for x in verification['cases'] if x['method']==m and x['status']=='complete']
        old=base['C'][m];new=None
        if candidates:
            case=candidates[-1];folder=Path(case['folder']);new=pooled(case['trials'],events(folder));new['gpu']=gpu_summary(events(root/'B'/folder.name));new['folder']=str(folder)
        result['methods'][m]={'before':old,'after':new,'delta_after_minus_before':None if new is None else {
            'rtf_mean':new['rtf']['mean']-old['rtf']['mean'],'rtf_p95':new['rtf']['p95']-old['rtf']['p95'],
            'deadline_miss_rate':new['deadline_miss_rate']-old['deadline_miss_rate'],
            'fifo_timeouts':new['write_timeouts']-old['write_timeouts'],'frame_gaps':new['frame_tracking']['sent_internal_gaps']-old['frame_tracking']['sent_internal_gaps'],
            'worklet_underruns':new['worklet_underruns']-old['worklet_underruns'],
            'missing_rebuffer_ms':new['worklet_missing_rebuffer_ms']-old['worklet_missing_rebuffer_ms'],
            'peak_GiB':new['gpu']['peak_GiB']-old['gpu']['peak_GiB'] if new['gpu'].get('peak_GiB') is not None else None,
            'apply_p95_ms':new['latency_ms']['rvq_apply_ms']['p95']-old['latency_ms']['rvq_apply_ms']['p95'] if new['latency_ms']['rvq_apply_ms']['p95'] is not None else None,
            'graph_p95_ms':new['latency_ms']['browser_graph_ms_estimate']['p95']-old['latency_ms']['browser_graph_ms_estimate']['p95'] if new['latency_ms']['browser_graph_ms_estimate']['p95'] is not None else None}}
        for name,value in [('before',old),('after',new)]:
            rows.append({'method':m,'revision':name,'status':'measured' if value else 'not_measured',
                'rtf_mean':value['rtf']['mean'] if value else None,'rtf_p95':value['rtf']['p95'] if value else None,
                'deadline_miss_rate':value['deadline_miss_rate'] if value else None,'fifo_timeouts':value['write_timeouts'] if value else None,
                'frame_gaps':value['frame_tracking']['sent_internal_gaps'] if value else None,'worklet_underruns':value['worklet_underruns'] if value else None,
                'missing_rebuffer_ms':value['worklet_missing_rebuffer_ms'] if value else None,
                'apply_p50_ms':value['latency_ms']['rvq_apply_ms']['p50'] if value else None,'apply_p95_ms':value['latency_ms']['rvq_apply_ms']['p95'] if value else None,
                'graph_p50_ms':value['latency_ms']['browser_graph_ms_estimate']['p50'] if value else None,'graph_p95_ms':value['latency_ms']['browser_graph_ms_estimate']['p95'] if value else None,
                'peak_GiB':value['gpu'].get('peak_GiB') if value else None,'applied':value['applied'] if value else None,'submitted':value['submitted'] if value else None})
    measured=sum(v['after'] is not None for v in result['methods'].values());result['status']='complete' if measured==5 else 'partial' if measured else 'awaiting_user_run'
    out=root/'comparison';out.mkdir(exist_ok=True);atomic(out/'comparison.json',result)
    with (out/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# H4-C I/O修正前後の比較','',f"状態: {result['status']}。未実施は未測定であり、0として扱わない。",'',
        '元Mainと修正後Mainは別Run。モデル・Prompt・画像・120秒×2・5秒更新・Buffer・FIFO Timeoutは保持し、条件I/Oの実行ThreadとGeminiの監査付き再試行運用を変更する。',
        'Geminiの旧PeakはMRT2初期化後からの監視、新版は起動前からの外部監視であり、起動時Peakは完全に同じ範囲ではない。T5はWorklet書込時刻の推定で物理出音ではない。','',
        '|方式|版|RTF平均|RTF p95|FIFO Timeout|Frame欠番|Underrun|不足/再buffer ms|適用p95 ms|T5 p95 ms|Peak GiB|適用/入力|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        def f(k):return '未測定' if r[k] is None else f"{r[k]:.3f}" if isinstance(r[k],float) else str(r[k])
        lines.append('|'+ '|'.join([r['method'],r['revision'],*[f(k) for k in ['rtf_mean','rtf_p95','fifo_timeouts','frame_gaps','worklet_underruns','missing_rebuffer_ms','apply_p95_ms','graph_p95_ms','peak_GiB']],f('applied')+'/'+f('submitted')])+'|')
    lines += ['','失敗・中断Attemptはcomparison.jsonのverification.casesに保持。完了した再試行を選んだ場合も過去の失敗を削除しない。有限回の観測でUnderrun 0でも全環境での無欠落は保証しない。','']
    (out/'comparison.md').write_text('\n'.join(lines))
    # Plot when the plotting environment exists; otherwise emit a ready command.
    import importlib.util
    if importlib.util.find_spec('matplotlib'):
        import os
        os.environ.setdefault('MPLCONFIGDIR','/tmp/h4_fix_plot')
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout='constrained');ms=list(result['methods'])
        for ax,key,title in zip(axes,['write_timeouts','worklet_underruns','rtf'],['FIFO timeouts','Worklet underruns','Mean RTF']):
            for i,version in enumerate(['before','after']):
                vals=[result['methods'][m][version] for m in ms];ys=[(v['rtf']['mean'] if key=='rtf' else v[key]) if v else float('nan') for v in vals]
                ax.bar([j+(i-.5)*.35 for j in range(len(ms))],ys,.35,label=version)
            ax.set_xticks(range(len(ms)),ms);ax.set_title(title);ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        fig.suptitle('H4-C IO revision: missing after bars mean not measured')
        fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    return {'status':result['status'],'measured_after_methods':measured,'output':str(out),'plot_command':'H4_PYTHON=../.venv-h1-metrics/bin/python bash scripts/run_h4_realtime_fixed.sh --compare'}
