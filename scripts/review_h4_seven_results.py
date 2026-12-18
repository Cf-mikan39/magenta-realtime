#!/usr/bin/env python3
"""AGENTS28 saved-data integration. Never calls an inference/API adapter."""
import bisect
from collections import Counter,defaultdict
import csv
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from evaluation.h4.common import config,absolute,read,checked,checked_parent,atomic,digest,percentiles
from evaluation.h4.analysis import events,trial_summary,gpu_summary,verify
METHODS=['MRT2','V1','V2','V3','D1','D2','D3','D4']
LABELS=['MRT2 only','Gemini','Gemma','Qwen','Audio CLIP','Audio ImageBind','Text CLIP','Text ImageBind']
OUT=ROOT/'outputs/evaluation/h4_review_20261215_01'


def pooled(trials,rows):
    frames=[r for r in rows if r['event']=='audio_generated' and r.get('trial') in trials]
    values=list(trials.values());updates=[u for t in values for u in t['updates']]
    return {'frames':len(frames),'rtf':percentiles([r['compute_ms']/40 for r in frames]),'compute_ms':percentiles([r['compute_ms'] for r in frames]),
        'deadline_misses':sum(r['compute_ms']>40 for r in frames),'deadline_miss_rate':sum(r['compute_ms']>40 for r in frames)/len(frames),
        'submitted':len(updates),'applied':sum(t['applied_updates'] for t in values),'played':sum(t['played_updates'] for t in values),
        'latency_ms':{k:percentiles([u[k] for u in updates if u[k] is not None]) for k in ['embedding_ms','rvq_ready_ms','rvq_apply_ms','audio_send_ms','browser_graph_ms_estimate']},
        'write_timeouts':sum(t['audio_write_timeouts'] for t in values),'server_underruns':sum(t['server_underrun_events'] for t in values),
        'server_missing_ms':sum(t['server_missing_samples'] for t in values)/48,
        'worklet_underruns':sum(t.get('worklet',{}).get('underruns',0) for t in values),
        'worklet_missing_rebuffer_ms':sum(t.get('worklet',{}).get('missing_and_rebuffer_ms',0) for t in values),
        'condition_errors':sum(t['condition_errors'] for t in values),'queue_replaced':sum(t['queue_replaced'] for t in values),
        'frame_tracking':{k:sum(t['frame_tracking'][k] for t in values) for k in values[0]['frame_tracking']},'updates':updates}


def lineage(rows,images):
    result=[]
    for trial in ['main_0','main_1']:
        rs=[x for x in rows if x.get('trial')==trial]
        t0=[x for x in rs if x['event']=='browser' and x['kind']=='t0'];t1={x['sequence']:x for x in rs if x['event']=='t1'}
        encoded=[x for x in rs if x['event']=='style_encode']
        vlm=[x for x in rs if x['event']=='vlm_response'];published={x['sequence']:x for x in rs if x['event']=='t2_embedding'}
        applied={x['sequence']:x for x in rs if x['event']=='t2_rvq_t3'};generated={x['frame_id']:x for x in rs if x['event']=='audio_generated'}
        # The original logger omits visual_processing. One sequential worker,
        # no queue replacement, and its sequence-labelled encode completions
        # provide the response association without inventing missing events.
        if vlm:
            assert len(encoded)==len(vlm)==len(t0)
            assert not any(x['event']=='queue_replaced' for x in rs)
        responses={p['sequence']:v for p,v in zip(encoded,vlm)}
        for x in t0:
            s=x['sequence'];im=images[(s-1)%3];g=generated[applied[s]['frame_id']]
            assert x['image_id']==im['id'] and t1[s]['image_sha256']==im['image_sha256']
            assert x['t0_server_seconds']<=t1[s]['t']<=published[s]['t']<=applied[s]['t3']<=g['t']
            assert g['sequence']==s and g['rvq6']==applied[s]['rvq6']
            if vlm:assert t1[s]['t']<=responses[s]['t']<=published[s]['t']
            sent=[v for v in rs if v['event']=='t4_send' and v.get('sequence')==s]
            played=[v for v in rs if v['event']=='browser' and v['kind']=='t5' and v['frame'].get('sequence')==s]
            for v in sent:assert v['rvq6']==generated[v['frame_id']]['rvq6'] and generated[v['frame_id']]['sequence']==s
            for v in played:assert v['frame']['rvq6']==generated[v['frame']['frame_id']]['rvq6'] and generated[v['frame']['frame_id']]['sequence']==s
            result.append({'trial':trial,'sequence':s,'image_id':im['id'],'rvq6':g['rvq6'],'sent_frames':len(sent),'played_frames':len(played),'fresh_vlm_response':s in responses})
    return result


def gaps(rows):
    result={}
    for trial in ['main_0','main_1']:
        rs=[r for r in rows if r.get('trial')==trial];start=next(r['t'] for r in rs if r['event']=='trial_begin')
        sent=[r for r in rs if r['event']=='t4_send'];times=[r['t'] for r in sent];generated={r['frame_id']:r for r in rs if r['event']=='audio_generated'}
        losses=[r for r in rs if r['event']=='audio_write_timeout'];sent_ids={r['frame_id'] for r in sent}
        missing=sorted(set(range(min(sent_ids),max(sent_ids)+1))-sent_ids)
        assert missing==sorted(r['frame_id'] for r in losses)
        drops=[]
        for loss in losses:
            g=generated[loss['frame_id']];i=bisect.bisect_right(times,loss['t'])-1
            prev=sent[i];after=sent[i+1] if i+1<len(sent) else None
            inp=[r for r in rs if r['event']=='t1' and r['t']<=loss['t']]
            drops.append({'frame_id':loss['frame_id'],'offset_s':loss['t']-start,'generate_ms':g['compute_ms'],
                'generate_to_failed_write_ms':(loss['t']-g['t'])*1000,'previous_send_frame':prev['frame_id'],
                'send_gap_ms':(after['t']-prev['t'])*1000 if after else None,
                'last_input_sequence':inp[-1]['sequence'] if inp else None,'generated_condition_sequence':g['sequence']})
        intervals=[{'previous_frame':a['frame_id'],'next_frame':b['frame_id'],'offset_s':a['t']-start,'gap_ms':(b['t']-a['t'])*1000} for a,b in zip(sent,sent[1:])]
        result[trial]={'drops':drops,'missing_frame_ids':missing,'send_interval_ms':percentiles([x['gap_ms'] for x in intervals]),'send_stalls_over_100ms':[x for x in intervals if x['gap_ms']>100]}
    return result


def vlm_details(a,arows,crows):
    steady=[x for x in a if not x['warmup'] and x['status']=='complete'];responses=[r for r in crows if r['event']=='vlm_response' and r.get('trial','').startswith('main_')]
    encodes=[r for r in crows if r['event']=='style_encode' and r.get('trial','').startswith('main_')]
    stage_keys=set(k for x in steady for k in x['stages'])
    v={'A_stages_ms':{k:percentiles([x['stages'].get(k,0) for x in steady]) for k in stage_keys},
       'C_vlm_ms':percentiles([r['inference_ms'] for r in responses]),'C_style_encode_ms':percentiles([r['elapsed_ms'] for r in encodes]),
       'C_stages_ms':{k:percentiles([r['stages'].get(k,0) for r in encodes]) for k in ['musiccoca_text_total_ms','mapper_ms']},
       'cache_hits':sum(r['cache_hits'] for r in encodes),'tag_count':sum(r['text_count'] for r in encodes),
       'all_hit_updates':sum(r['cache_hits']==r['text_count'] for r in encodes),
       'first_response_ms':responses[0]['inference_ms'],'first_style_encode_ms':encodes[0]['elapsed_ms'],
       'C_raw_unique_count':len(set(r['raw'] for r in responses)),
       'A_vlm_first3_ms':[r['inference_ms'] for r in arows if r['event']=='vlm_response'][:3]}
    v['raw_outputs_by_sequence']=[{'trial':r['trial'],'sequence':e['sequence'],'raw':r['raw'],'cache_hits':e['cache_hits'],'tag_count':e['text_count'],'vlm_ms':r['inference_ms'],'encode_ms':e['elapsed_ms']} for r,e in zip(responses,encodes)]
    applied={(r['trial'],r['frame_id']) for r in crows if r['event']=='t2_rvq_t3'}
    v['C_first_applied_frame_rvq_ms']=percentiles([r['rvq_ms'] for r in crows if r['event']=='audio_generated' and (r['trial'],r['frame_id']) in applied])
    return v


def main():
    c=config();root=absolute(c['output']);OUT.mkdir(exist_ok=True,parents=True);parent=checked_parent(c)
    inputs={};pin=lambda p:inputs.update({str(p):digest(p)})
    verification=verify(c);images=checked(root/'selection.json')['rows'];pin(root/'selection.json');pin(root/'freeze.json');pin(absolute(c['h3'])/'freeze.json');pin(absolute(c['parent']))
    main={};A={};B={};diagnosis={};vlm={};audits={};trials_all={};update_rows=[]
    for m in METHODS:
        folder=root/'C'/('V1' if m=='V1' else 'main_'+m);rows=events(folder);pin(folder/'events.jsonl');manifest=checked(folder/'manifest.json');pin(folder/'manifest.json')
        assert manifest['config']==c and manifest['method']==m and manifest['models']==parent['models']
        trials={t:trial_summary([r for r in rows if r.get('trial')==t]) for t in ['main_0','main_1']}
        begins=[r for r in rows if r['event']=='trial_begin' and r['trial'] in trials]
        assert len(begins)==2 and all(b['options']==c['main'] for b in begins)
        ends=[r for r in rows if r['event']=='trial_end' and r['trial'] in trials];assert len(ends)==2
        assert all(t['state_initializations']==1 for t in trials.values())
        main[m]=pooled(trials,rows);trials_all[m]=trials
        for u in main[m]['updates']:update_rows.append({'method':m,**u})
        diagnosis[m]=gaps(rows)
        if m!='MRT2':audits[m]=lineage(rows,images);assert len(audits[m])==48
        trace=root/'B'/folder.name/'events.jsonl';grows=events(trace.parent) if trace.exists() else rows
        if trace.exists():pin(trace)
        gpu=gpu_summary(grows);starts=[r['t'] for r in rows if r['event']=='t2_rvq_t3'] or [r['t'] for r in rows if r['event']=='server_ready']
        gpu['steady']=gpu_summary([r for r in grows if min(starts)<=r['t']<=max(e['t'] for e in ends)])
        gpu['scope']='external monitor including MRT2 load' if trace.exists() else 'in-server monitor; starts after MRT2 load, cannot exclude a missed initialization peak'
        main[m]['gpu']=gpu;B[m]={'coexist':gpu}
        if m=='MRT2':continue
        path=root/'A'/m/'samples.json';pin(path);a=read(path);arows=events(path.parent);pin(path.parent/'events.jsonl');am=checked(path.parent/'manifest.json');pin(path.parent/'manifest.json');assert am['config']==c and am['models']==parent['models']
        assert len(a)==33 and sum(r['warmup'] for r in a)==3
        steady=[r for r in a if not r['warmup']];ok=[r for r in steady if r['status']=='complete']
        A[m]={'attempted':len(steady),'failures':len(steady)-len(ok),'warmup':3,'latency_ms':percentiles([r['latency_ms'] for r in ok]),
              'first_inference':a[0],'initialization_ms':next(r['load_ms'] for r in arows if r['event']=='condition_models_constructed'),
              'stages_ms':{k:percentiles([r['stages'].get(k,0) for r in ok]) for k in set(k for r in ok for k in r['stages'])}}
        B[m]['standalone']=gpu_summary(arows)
        if m.startswith('V'):vlm[m]=vlm_details(a,arows,rows)
    journal=[read(p) for p in sorted((root/'gemini/attempts').glob('*.json'))]
    for p in (root/'gemini/attempts').glob('*.json'):pin(p)
    state=read(root/'gemini/state.json');pin(root/'gemini/state.json')
    assert len(journal)==state['physical_requests']==81
    api={'physical_requests':81,'attempts':Counter(x['status'] for j in journal for x in j['attempts']),
         'model_versions':Counter(j.get('response',{}).get('model_version') for j in journal),
         'recorded_model':checked(root/'C/V1/manifest.json')['models']['methods']['V1'],
         'pricing_unknown':True,'new_requests_by_this_script':0}
    api['A_pacing_wait_ms']=percentiles([s['stages'].get('gemini_pacing_wait_ms',0) for s in read(root/'A/V1/samples.json')])
    api['C_pacing_wait_events']=sum(x['event']=='gemini_pacing_wait' for x in events(root/'C/V1'))
    old=read(root/'report/review.json');pin(root/'report/review.json')
    for m in METHODS:
        if m=='V1':continue
        for key in ['mean','p50','p95','p99','max']:assert main[m]['rtf'][key]==old['main'][m]['rtf'][key]
    result={'schema':'h4_seven_review_v1','verification':verification,'config':c,'A':A,'B':B,'C':main,
            'trials':trials_all,'lineage':audits,'audio_diagnosis':diagnosis,'vlm_diagnosis':vlm,'gemini':api,'inputs_sha256':inputs,'script_sha256':digest(__file__)}
    atomic(OUT/'review.json',result)
    with (OUT/'updates.csv').open('w') as f:
        w=csv.DictWriter(f,list(update_rows[0]));w.writeheader();w.writerows(update_rows)
    # All original artifacts must remain byte-for-byte unchanged during review.
    assert all(digest(p)==sha for p,sha in inputs.items())
    plot(result)
    write_report(result)
    print(json.dumps({'output':str(OUT),'gemini':api,'C':{m:{k:v[k] for k in ['frames','applied','played','worklet_underruns','write_timeouts']} for m,v in main.items()}},ensure_ascii=False))


def plot(v):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/h4_review_matplotlib')
    import matplotlib
    matplotlib.use('Agg');matplotlib.rcParams['svg.hashsalt']='h4-seven-review'
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(17,10),layout='constrained');methods=METHODS[1:];labels=LABELS[1:];x=np.arange(7)
    for ax,key,title in [(axes[0,0],'latency_ms','A: condition latency (ms)')]:
        ax.bar(x-.18,[v['A'][m][key]['p50'] for m in methods],.36,label='p50');ax.bar(x+.18,[v['A'][m][key]['p95'] for m in methods],.36,label='p95');ax.set_title(title);ax.legend()
    axes[0,1].bar(x-.18,[v['B'][m]['standalone']['peak_GiB'] for m in methods],.36,label='Standalone')
    axes[0,1].bar(x+.18,[v['B'][m]['coexist']['peak_GiB'] for m in methods],.36,label='With MRT2');axes[0,1].set_title('B: sampled peak VRAM (GiB)*');axes[0,1].legend()
    axes[0,2].bar(x-.18,[v['C'][m]['rtf']['mean'] for m in methods],.36,label='Mean');axes[0,2].bar(x+.18,[v['C'][m]['rtf']['p95'] for m in methods],.36,label='p95');axes[0,2].axhline(1,color='red',ls='--');axes[0,2].axhline(v['C']['MRT2']['rtf']['mean'],color='gray',ls=':',label='MRT2 mean');axes[0,2].set_title('C: generation RTF');axes[0,2].legend()
    for ax,key,title in [(axes[1,0],'rvq_apply_ms','C: T0 to condition apply (ms)'),(axes[1,1],'browser_graph_ms_estimate','C: T0 to Worklet write (ms, estimated)')]:
        ax.bar(x-.18,[v['C'][m]['latency_ms'][key]['p50'] for m in methods],.36,label='p50');ax.bar(x+.18,[v['C'][m]['latency_ms'][key]['p95'] for m in methods],.36,label='p95');ax.set_title(title);ax.legend()
    axes[1,2].bar(x-.18,[v['C'][m]['worklet_underruns'] for m in methods],.36,label='Worklet underruns');axes[1,2].bar(x+.18,[v['C'][m]['frame_tracking']['sent_internal_gaps'] for m in methods],.36,label='Missing generated frames');axes[1,2].set_title('C: continuity failures (counts)');axes[1,2].legend()
    for ax in axes.flat:ax.set_xticks(x,labels,rotation=45,ha='right');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('H4 seven methods: saved fixed Validation runs; 120 s x 2, updates every 5 s\n*Gemini coexist monitor starts after MRT2 load. Worklet write is not physical audio output.')
    for ext in ['png','svg']:fig.savefig(OUT/('seven_methods.'+ext),dpi=160,**({'metadata':{'Date':None}} if ext=='svg' else {}))
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');n=np.arange(3);width=.19
    for i,(name,values) in enumerate([
        ('A VLM',[v['vlm_diagnosis'][m]['A_stages_ms']['vlm_api_ms']['p50'] for m in ['V1','V2','V3']]),
        ('C VLM',[v['vlm_diagnosis'][m]['C_vlm_ms']['p50'] for m in ['V1','V2','V3']]),
        ('A text+mapper',[v['vlm_diagnosis'][m]['A_stages_ms']['musiccoca_text_total_ms']['p50'] for m in ['V1','V2','V3']]),
        ('C style encode',[v['vlm_diagnosis'][m]['C_style_encode_ms']['p50'] for m in ['V1','V2','V3']])]):ax.bar(n+(i-1.5)*width,values,width,label=name)
    ax.set_xticks(n,['Gemini','Gemma','Qwen']);ax.set_ylabel('Stage median (ms)');ax.set_title('A/C difference: VLM inference vs text embedding reuse');ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    for ext in ['png','svg']:fig.savefig(OUT/('vlm_stages.'+ext),dpi=160,**({'metadata':{'Date':None}} if ext=='svg' else {}))
    plt.close(fig)


def write_report(v):
    def f(x):return '未測定' if x is None else f'{x:.2f}'
    def table(header,rows):return '\n'.join(['|'+'|'.join(header)+'|','|'+'|'.join(['---']*len(header))+'|']+['|'+'|'.join(map(str,row))+'|' for row in rows])
    labels=dict(zip(METHODS,LABELS));methods=METHODS[1:];root=absolute(config()['output'])
    diagnostic={}
    for folder in sorted((OUT/'diagnostics').glob('*')):
        path=folder/'diagnostic.json'
        if not path.exists():continue
        d=read(path)
        if 'physical_api_requests' in d:
            diagnostic[folder.name]=d;continue
        item={'status':d['status'],'script_sha256':d['script_sha256'],'image_write_offloaded':d.get('image_write_offloaded',False)}
        if d['status']=='complete':
            rows=events(folder);item['trial']=trial_summary([r for r in rows if r.get('trial')=='pilot_0'])
            item['failed_writes']=[r for r in rows if r['event']=='diag_write_end' and not r['success']]
            item['loop_stacks']=[r for r in rows if r['event']=='diag_loop_stack']
            item['loop_lags']=[r for r in rows if r['event']=='diag_loop_lag']
            item['gc']= [r for r in rows if r['event']=='diag_gc']
            item['offloaded_writes']=[r for r in rows if r['event']=='diag_offloaded_image_write']
        item['source_files']={str(p.relative_to(folder)):digest(p) for p in folder.rglob('*') if p.is_file()}
        diagnostic[folder.name]=item
    atomic(OUT/'diagnostics.json',diagnostic)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout='constrained')
    for ax,key in zip(axes,['D1_observed_retry01','D1_write_thread']):
        rows=events(OUT/'diagnostics'/key)
        start=next(r['t'] for r in rows if r['event']=='trial_begin')
        sent=[r for r in rows if r['event']=='t4_send']
        ax.plot([b['t']-start for a,b in zip(sent,sent[1:])],[(b['t']-a['t'])*1000 for a,b in zip(sent,sent[1:])],label='Audio send interval',lw=.8)
        writes=[r for r in rows if r['event']=='audio_write_timeout']
        for i,x in enumerate(writes):ax.axvline(x['t']-start,color='red',ls='--',label='FIFO write timeout' if i==0 else None)
        lags=[r for r in rows if r['event']=='diag_loop_lag' and 0<=r['t']-start<=46]
        ax.scatter([r['t']-start for r in lags],[r['elapsed_ms'] for r in lags],color='orange',label='Heartbeat interval (10 ms target)',zorder=3)
        ax.set_title(key+' — separate 45 s diagnostic, not Main');ax.set_xlabel('Seconds since trial begin');ax.set_ylabel('Interval (ms)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    limit=max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:ax.set_ylim(0,limit)
    for ext in ['png','svg']:fig.savefig(OUT/('audio_diagnostic.'+ext),dpi=160,**({'metadata':{'Date':None}} if ext=='svg' else {}))
    plt.close(fig)
    rows=[]
    for m in methods:
        a=v['A'][m];s=a['latency_ms'];rows.append([labels[m],*[f(s[k]) for k in ['mean','p50','p95','p99','max']],f(a['initialization_ms']),f(a['first_inference']['latency_ms']),f"{a['failures']}/{a['attempted']}"])
    lines=['# H4 全7方式の統合結果と原因調査（2026-12-15）','',
      'AGENTS28に対応。既存のA/B/C元データを読み取り、別出力先`outputs/evaluation/h4_review_20261215_01/`へ集計した。AGENTS27のsummary、report、Freeze、イベント、Gemini応答は上書きしていない。今回の新規Gemini API要求は0回。','',
      '## 実験条件と監査','',
      '- MUSE-VA Validationの固定3画像。Aは3 Warm-up＋30計測／方式。Cは120秒×2、5秒間隔、各方式48更新。各試行内の生成状態は維持し、初期化は1回。',
      '- 固定モデル・Prompt・最大5タグ（超過時は元応答を保持して先頭5個を採用）・Mapper・RVQを保持。全Manifestのモデル定義とConfigを親登録と照合し、H1/H3/H4の検証も通過。',
      '- CのRTFは全生成フレームをプールする。分位点は標本分位点であり、上位標本の平均ではない。遅い初回・失敗・欠落も保持する。',
      '- 7方式すべて48件のT0、受信画像SHA、条件公開、RVQ適用、生成Frame ID、送信・WorkletのSequence/RVQ対応を再照合した。VLM応答は単一Workerの順序とSequence付きStyleEncoder完了で対応付ける（元ログにはvisual_processingは保存されていない）。推論中の時間はT0→T3内に含まれる。',
      '- Geminiの別途計測先は元H4の`A/V1`と`C/V1`。要求33＋48＝81、保存Attemptは81成功、失敗0、再試行0。要求モデル・応答model_versionとも全件`gemini-3.5-flash-lite`。サーバーが返す名前以上の内部Versionは特定できない。',
      f"- Gemini送信間隔設定は1秒。Aの明示待機は純粋Latencyから除外し、待機時間p95は{f(v['gemini']['A_pacing_wait_ms']['p95'])} ms。Cの明示待機イベントは{v['gemini']['C_pacing_wait_events']}件。料金単価未設定のため金額は推定しない。",'',
      '## 表A：画像→RVQの静的Latency（ms）','',
      table(['方式','Mean','p50','p95','p99','最大','モデル準備','初回条件生成','失敗/定常試行'],rows),'',
      'モデル準備はコンストラクタ＋Direct Worker準備で、MusicCoCaのlazy loadやOllamaの初回ロードを全て含む値ではない。初回推論は別列に含める。段階別Mean/分位点はreview.jsonのA.stages_msに保存。Mapperはmusiccoca_text_total_msの内数なので加算しない。API時間には通常のネットワーク往復を含む。','',
      '## 表B：GPU占有量','']
    rows=[];base=v['B']['MRT2']['coexist']['peak_GiB']
    for m in methods:
        b=v['B'][m];g=b['coexist'];steady=g['steady'];rows.append([labels[m],f(b['standalone']['peak_GiB']),f(g['peak_GiB']),f(g['peak_GiB']-base),f(steady['used_bytes_distribution']['p50']/2**30),f(steady['gpu_percent']['mean'])])
    lines += [table(['方式','単独Peak GiB','同時Peak GiB','MRT2との差 GiB','同時定常中央値 GiB','同時定常GPU平均 %'],rows),'',
      f'MRT2単独Peakは{f(base)} GiB。Gemini単独の0.44 GiBはドライバ等のアイドル占有で、API本体がこのGPU上にあるという意味ではない。ローカルMusicCoCa/Mapper/RVQはCPUで実行する。',
      'Geminiの同時実行VRAMはサーバー内NVML監視であり、MRT2初期ロード後からの観測。ローカル6方式の外部監視は起動前から取得しているため、Geminiの起動時Peakを同等に検証したとは言わない。目標50msの実間隔・PID別Peak・役割はreview.jsonのB。',
      'JAX事前確保は未変更。値は予約領域・キャッシュ・ドライバを含むシステム占有で、モデル固有の必要メモリではない。ローカルMainのOOMメッセージ検出は0。Geminiは完了・生成継続を確認したが、起動ターミナルの全文ログは保存されておらずOOM件数を包括的に監査できない。','',
      '## 表C：連続生成性能','']
    rows=[]
    for m in METHODS:
        x=v['C'][m];rows.append([labels[m],f"{x['rtf']['mean']:.3f}",f"{x['rtf']['p95']:.3f}",*[f(x['compute_ms'][k]) for k in ['p50','p95','p99']],f"{x['deadline_miss_rate']*100:.3f}",x['write_timeouts'],x['worklet_underruns'],x['frame_tracking']['sent_internal_gaps']])
    lines += [table(['方式','RTF平均','RTF p95','生成p50 ms','p95 ms','p99 ms','40ms超過 %','FIFO Timeout','Underrun','内部欠番'],rows),'',
      '全方式で平均RTF・RTF p95は1未満。Geminiの平均RTFは良好でも、初回試行でUnderrun 6回、FIFO Timeoutと内部欠番が25件あった。生成計算速度だけで連続再生の完全性を判断できない。7方式＋MRT2単独すべてBackendゼロ埋め不足は0、フレーム順序異常も0。満杯FIFOによる欠落はゼロ埋め不足とは異なる。','',
      '## 表D：画像更新の適用とブラウザ処理（ms）','']
    rows=[]
    for m in methods:
        x=v['C'][m];a=x['latency_ms']['rvq_apply_ms'];b=x['latency_ms']['browser_graph_ms_estimate']
        rows.append([labels[m],*[f(a[k]) for k in ['p50','p95','max']],*[f(b[k]) for k in ['p50','p95','max']],f"{x['applied']}/48",f"{x['played']}/48",f(x['worklet_missing_rebuffer_ms'])])
    lines += [table(['方式','T0→T3 p50','p95','最大','T0→T5 p50','p95','最大','適用','追跡','不足/再buffer ms'],rows),'',
      '**T5はAudioWorklet出力バッファへの書込時刻の推定**であり、物理スピーカーの出音・知覚的な音楽切替時刻ではない。最小RTTによる時計オフセット、誤差指標、render quantumは元イベントに保持。今回も実機での最終確認は未実施。','',
      '![全7方式](../outputs/evaluation/h4_review_20261215_01/seven_methods.png)','',
      '## Direct音声欠落：観測と直接機構','',
      '元のMainで失われたFrame IDは、すべてaudio_write_timeoutのIDと一致した。MRT2は波形と次の生成状態を既に計算した後、満杯FIFOへの書込が100msで失敗し、元Producerのcontinueでその波形を捨てる。後で同じフレームを再送しないため送信とWorklet双方に欠番が残る。send_audio側が止まると、サーバーFIFOは満杯でもブラウザBufferは減るので、サーバー不足0とWorklet Underrunは両立する。','',
      '元のDirect欠落（時刻はtrial_beginからの秒、元の入力T0そのものではない）：','']
    rows=[]
    for m in ['D1','D2','D3']:
        for x in v['audio_diagnosis'][m]['main_0']['drops']:rows.append([labels[m],x['frame_id'],f(x['offset_s']),x['last_input_sequence'],f(x['generate_ms']),f(x['generate_to_failed_write_ms']),f(x['send_gap_ms'])])
    lines += [table(['方式','Frame ID','秒','直近画像Seq','生成ms','生成後～書込失敗ms','送信間隔ms'],rows),'',
      'Audio CLIPの欠落は画像7/8の付近で、モデルロード直後・最初の画像だけの現象ではない。Directモデルはserver_readyより前にロード済みである。GPU演算だけが間に合わなかったという説明には合わない。','',
      '### 独立した45秒診断','',
      'D1を実WebUI経路で45秒・5秒更新・9画像、同じBuffer3フレーム／書込Timeout100msで追加観測した。Mainには合算しない。イベントループHeartbeat、25ms目標の停止中スタック、FIFO前後占有、送信、GCを記録した。診断フック初版は音声開始前のasyncio初期化で失敗し、失敗記録を残した別フォルダretry01で修正した。','']
    rows=[]
    for key in ['D1_observed_retry01','D1_write_thread']:
        if key not in diagnostic or diagnostic[key]['status']!='complete':continue
        x=diagnostic[key];t=x['trial'];rows.append([key,t['submitted_updates'],t['audio_write_timeouts'],t['frame_tracking']['sent_internal_gaps'],t.get('worklet',{}).get('underruns'),f(t.get('worklet',{}).get('missing_and_rebuffer_ms'))])
    lines += [table(['診断条件','入力','FIFO Timeout','欠番','Underrun','不足/再buffer ms'],rows),'',
      '観測条件では、共有ディスク上のPath.write_bytes内（pathlib.py:1036、open/closeを含むwithブロック）にイベントループが停止していた。書込失敗時のFIFOは5,760 samples＝3フレームで満杯。生成は続き、100ms待って失敗した。停止区間のGCが主要因という証拠は得られなかった。',
      '別診断では、**画像保存だけをawait asyncio.to_thread(path.write_bytes, data)に変更**し、同じEncoder・Projection・音声生成・Buffer・Timeoutで観測した。保存自体に約100msかかる場面もあったが、上表のとおりこの短い診断では欠落を回避した。保存先・音楽条件を変えて症状を隠す対策ではなく、同期I/Oを音声送信イベントループから移す対策である。ただし1回ずつ45秒の診断で、恒久的なゼロ欠落の保証ではない。',
      '元Mainにはスタックと書込開始時刻がないため、過去の全4欠番をそれぞれ同じI/O停止へ完全に帰属させることはできない。再現診断で直接原因を確認し、元の同一コードと時系列に整合する有力原因と位置付ける。各試行でinput_1.png等を使い直すため、初回は新規作成、2回目は既存ファイル上書きとなる。初回のみという傾向と整合するが、共有FSの遅延分布を全件測定したわけではなく、初回だけ起こる保証はない。','',
      '![独立音声診断](../outputs/evaluation/h4_review_20261215_01/audio_diagnostic.png)','',
      '### 対策候補と適用範囲','',
      '- 優先はH4 Direct dispatchの同期画像保存を既存Worker/Threadへ移す小変更。Mainを置き換えず、修正後は別run IDで比較する。ThreadPool待ちやファイル名衝突・完了順序には注意し、保存完了後に元Workerを呼ぶ規則を保つ。',
      '- FIFO Timeout時に波形を捨てず再試行する案は、音声の遅延・停止処理・生成状態との対応が変わる。単にTimeoutやBufferを増やす案も応答性を悪化させ得るため、今回の原因調査では採用していない。',
      '- 元の通常WebUIにはDirect4方式のdispatchがない。今回の同期保存箇所はAGENTS27で追加したH4専用Direct接続であり、MRT2や学習済みDirectモデル固有の欠陥と解釈しない。','',
      '## Geminiの連続性について追加で分かったこと','',
      'Geminiも初回Mainのみ欠落があり、初期区間のほか約66～96秒にもTimeoutがあった。APIの応答待ち自体はawaitであり、それだけではイベントループを止めない。一方、H4の固定アダプターは毎要求のSDK Client生成、遅延import、同期の状態/Attemptジャーナル保存をイベントループ内で行う。',
      '外部socket接続を明示的に禁止し、元infer_onceへhttpx.MockTransportだけを渡す独立診断を行った。実API要求0、接続試行0で、SDK importやファイルI/O中のHeartbeat停止を観測した。これは実API Latencyの代替値ではなく、ネットワークなしでもローカル処理がループを止め得ることの確認。元Gemini Mainの個々の停止原因は、当時のスタックがないため未特定。',
      '今後はSDKを起動前に準備し、APIのpayload・1物理要求・監査規約を保ちながら同期I/Oをループから外す候補を検証する。通常WebUIのVlmBackendはクライアントを再利用するため、毎要求Clientを作るH4アダプターと完全に同じ構成ではない。今回のGemini Underrunを通常WebUIにそのまま一般化しない。','',
      '## Gemma・Qwen：A/Cの遅延差','']
    rows=[]
    for m in ['V1','V2','V3']:
        x=v['vlm_diagnosis'][m];rows.append([labels[m],f(x['A_stages_ms']['vlm_api_ms']['p50']),f(x['C_vlm_ms']['p50']),f(x['A_stages_ms']['musiccoca_text_total_ms']['p50']),f(x['C_style_encode_ms']['p50']),f(x['C_first_applied_frame_rvq_ms']['p50']),f"{x['cache_hits']}/{x['tag_count']}",x['all_hit_updates']])
    lines += [table(['方式','A VLM p50 ms','C VLM p50 ms','A Text+Mapper p50 ms','C Style取得 p50 ms','C初回適用RVQ p50 ms','タグHit','全タグHit更新/48'],rows),'',
      'AはタグEmbeddingのLRUを毎回クリアするため、約5タグ分のText Encoder＋Mapperを毎回実行する。Cでは共有LRUを保持し、同じ3画像からほぼ同じタグを再利用する。MusicCoCaの約0.98秒が大半の更新で省略される。Mapperの約73msはText+Mapper時間の内数である。',
      'Gemma/QwenのCのVLM本体p50はAよりむしろ長い。したがって「LRUがVLM推論まで省いた」「CではVLMを呼んでいない」という説明ではない。全48更新に新規vlm_responseとSequence付き条件公開・実RVQ・生成・再生があり、旧条件を新条件のT3として数えた証拠はない。',
      '初回Cではモデルロード・初回Text Encoderを含み、Gemma最大T0→T3は9.63秒、Qwenは4.83秒だった。少数の固定入力を繰り返すCの中央値だけで、毎回未知の画像・タグが現れる画面共有/カメラの応答性を予測しない。Aは未知タグに対するキャッシュMissを含む条件生成比較、Cはモデル常駐・タグ再利用・MRT2共存を含む実システムの反復応答性として解釈する。',
      '前処理は両者とも元画像→既存prepare_imageによる同じJPEG変換。Aは静的にRVQまで実行、Cは受信・待機・条件公開と実生成ThreadのRVQ/適用までを含む。Cの追加待ち時間があっても、Text再計算の省略が大きいため中央値が短くなる。各段階の中央値を足してEnd-to-End中央値を再構成してはいない。','',
      '![VLM段階別](../outputs/evaluation/h4_review_20261215_01/vlm_stages.png)','',
      '## H1/H3/H4を合わせた解釈','',
      'Direct-AudioはH1のFAD・目標VA・CLAPで良好で、H3の先頭6段RVQ変化率もCLIP 22.8%、ImageBind 26.5%とVLMより小さかった。H4ではDirect全方式が静的条件生成・反映速度で良好で、CLIPは同時VRAMも約19.15 GiBに抑えられた。一方、H4専用I/O経路の欠落対策は別途必要である。',
      'GeminiはH1のVLM内では主要平均指標が良好だったが、H3のRVQ変化率84.3%と大きく、H4ではAPI Latencyと実装由来の連続性問題がある。GPU占有はMRT2単独程度。Gemma/Qwenは外部APIなしで今回のCを欠落なく完了したが、同時占有約23 GiBとCold Startを伴う。H3の両モデル差に明確な統計的優劣を結論していない点も保持する。',
      'Text ImageBindは今回のCでDirect中唯一欠落0だったが、1回の固定系列だけで恒常的に最も安定と断定しない。異種指標の総合点は作らず、H4の速度から音楽品質の優劣は導かない。参照：[H1結果](h1_main_results_summary_20261209.md)、[H3 Test100](h3_test100_summary_20261215.md)。','',
      '## 未実施・次の作業と通常WebUI確認','',
      '実機ブラウザ・Remote SSH回線・実音声デバイス・知覚的な音楽切替は未検証。HeadlessのT5はソフトウェア推定である。NVMLは有限頻度であり、サンプル間の瞬間Peakを保証しない。固定3画像・2試行の記述統計で、有意な優劣や新規入力への一般化を主張しない。',
      '次は同期I/Oを外す最小修正を独立runとして検証し、必要なら起動済みモデル/新規画像を使った診断を増やす。その後ユーザーの実機確認とH4の条件差注記を確定する。H3 Test150は今回実行していない。将来再開する場合は既定CI規則と固定順列・既存Test100再利用を守り、H4の結果で対象を選び直さない。','',
      '通常WebUIの最小確認手順：','',
      '1. プロジェクトrootで`bash demo_run.sh`を起動（MRT2 Small、8001番）。Ollamaは従来どおり別ターミナルで起動しておく。',
      '2. VS Code Remote SSHのPortsで8001を転送し、ローカルブラウザで`http://localhost:8001`を開く。',
      '3. 再生を開始し、画像入力を有効にする。通常:VLMを0:1にしてGemma、次にQwen、必要ならキー設定済みGeminiを選ぶ。まず静止画像、次に画面共有/カメラで連続動作と音量・音切れを確認する。これは実機確認であり固定Mainの置換にはしない。',
      '4. 計測を自動化する場合は別のH4専用起動とStart H4を使う。Directは通常UIのモデル選択には存在しないので、H4サーバー起動時の--method D1～D4で確認する。元結果へ混在させず、新しい出力先に保存する。','',
      '## 再現と成果物','',
      '集計・図・本書の再生成（保存済みデータのみ、推論なし）：`../.venv-h1-metrics/bin/python -B scripts/review_h4_seven_results.py`。診断の再実行は別の未使用出力先を必須にする。','',
      '- `outputs/evaluation/h4_review_20261215_01/review.json`：7方式のA/B/C、試行、段階時間、入力SHA、モデルとAPI監査、欠番対応。',
      '- 同`updates.csv`：更新単位のT0→Embedding/RVQ/T3/T4/T5。',
      '- 同`diagnostics.json`と`diagnostics/`：追加診断・失敗・生イベント・スタック・スクリプト。',
      '- 同`seven_methods.png/svg`、`vlm_stages.png/svg`：比較図。',
      '- 同`files.json`：集計コードと報告書・図・診断出力のSHA。','']
    doc=ROOT/'docs/h4_realtime_results_review_20261215.md';doc.write_text('\n'.join(lines))
    atomic(OUT/'files.json',{'script_sha256':digest(__file__),'report_sha256':digest(doc),'files':{p.name:digest(p) for p in OUT.iterdir() if p.is_file() and p.name!='files.json'}})


if __name__=='__main__':main()
