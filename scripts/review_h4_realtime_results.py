#!/usr/bin/env python3
"""Final saved-data H4 report and scientific figures; no inference."""
import csv
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from evaluation.h4.common import config,absolute,read,atomic,percentiles,digest,checked
from evaluation.h4.analysis import events
LABELS={'MRT2':'MRT2 only','V2':'Gemma','V3':'Qwen','D1':'Audio CLIP','D2':'Audio ImageBind','D3':'Text CLIP','D4':'Text ImageBind'}


def fmt(value,digits=2):return '未測定' if value is None else f'{value:.{digits}f}'


def main():
    c=config();root=absolute(c['output']);inventory=read(root/'main_orchestration.json')
    if inventory['status']=='running':raise ValueError('Main still running; final report not generated')
    source=read(root/'summary.json');out=root/'report';out.mkdir(exist_ok=True)
    combined={};flat=[]
    for method in ['MRT2']+c['local_methods']:
        candidates=[r for r in inventory['cases'] if r['method']==method and r['status']=='complete']
        if not candidates:combined[method]={'status':'failed_or_unmeasured'};continue
        case=candidates[-1];name=Path(case['folder']).name;trials=source['C'][name]
        names=[t for t in trials if t.startswith('main_')];vs=[trials[n] for n in names]
        rows=events(case['folder']);generated=[r for r in rows if r['event']=='audio_generated' and r.get('trial') in names]
        latencies={key:[u[key] for v in vs for u in v['updates'] if u[key] is not None]
            for key in ['embedding_ms','rvq_ready_ms','rvq_apply_ms','audio_send_ms','browser_graph_ms_estimate']}
        for n,v in zip(names,vs):
            for u in v['updates']:flat.append({'method':method,'trial':n,**u})
        value={'status':'complete','folder':case['folder'],'trials':len(vs),'frames':len(generated),
            'compute_ms':percentiles([r['compute_ms'] for r in generated]),'rtf':percentiles([r['compute_ms']/40 for r in generated]),
            'latency_ms':{k:percentiles(v) for k,v in latencies.items()},
            'deadline_miss_rate':sum(r['compute_ms']>40 for r in generated)/len(generated),
            'state_initializations_per_trial':[v['state_initializations'] for v in vs],
            'submitted':sum(v['submitted_updates'] for v in vs),'applied':sum(v['applied_updates'] for v in vs),
            'played':sum(v['played_updates'] for v in vs),
            'server_underruns':sum(v['server_underrun_events'] for v in vs),
            'server_missing_ms':sum(v['server_missing_samples'] for v in vs)/48,
            'browser_underruns':sum(v.get('worklet',{}).get('underruns',0) for v in vs),
            'browser_missing_rebuffer_ms':sum(v.get('worklet',{}).get('missing_and_rebuffer_ms',0) for v in vs),
            'write_timeouts':sum(v['audio_write_timeouts'] for v in vs),'queue_replaced':sum(v['queue_replaced'] for v in vs),
            'condition_errors':sum(v['condition_errors'] for v in vs),
            'upload_errors':sum(v.get('upload_errors',0) for v in vs),
            'sent_order_errors':sum(v['frame_tracking']['sent_out_of_order'] for v in vs),
            'played_order_errors':sum(v['frame_tracking']['played_out_of_order'] for v in vs),
            'sent_internal_gaps':sum(v['frame_tracking']['sent_internal_gaps'] for v in vs),
            'played_internal_gaps':sum(v['frame_tracking']['played_internal_gaps'] for v in vs),
            'unplayed_sent_frames_including_shutdown_tail':sum(v['frame_tracking']['unplayed_sent_frames_including_shutdown_tail'] for v in vs),
            'gpu':source['B'].get(name,{}),
            'clock': [x for v in vs for x in v['clock_calibrations']]}
        combined[method]=value
    original_sources={}
    for case in inventory['cases']:
        if case['status']!='complete':continue
        manifest=checked(Path(case['folder'])/'manifest.json')
        for path,sha in manifest['sources'].items():
            if '/evaluation/h4/' not in path and '/linux_web/h4/' not in path and not path.endswith(('h4_realtime_benchmark.py','run_h4_realtime_benchmark.sh')):
                original_sources.setdefault(path,set()).add(sha)
    assert all(len(shas)==1 and digest(path)==next(iter(shas)) for path,shas in original_sources.items())
    source_agreement={path:list(shas) for path,shas in original_sources.items()}
    atomic(out/'original_source_agreement.json',source_agreement)
    equivalence=read(root/'condition_equivalence.json')
    assert all(digest(root/'A'/m/'samples.json')==v['samples_sha256'] and v['equal']==v['total'] for m,v in equivalence['methods'].items())
    record={'source_summary_sha256':digest(root/'summary.json'),'script_sha256':digest(__file__),'original_source_agreement':source_agreement,
        'condition_equivalence_sha256':digest(root/'condition_equivalence.json'),
        'main':combined,'A':source['A'],'main_inventory':inventory,
        'pilot_inventory':read(root/'pilot_orchestration.json'),'overhead':read(root/'overhead/comparison.json')}
    atomic(out/'review.json',record)
    if flat:
        with (out/'updates.csv').open('w') as f:
            writer=csv.DictWriter(f,list(flat[0]));writer.writeheader();writer.writerows(flat)
    os.environ.setdefault('MPLCONFIGDIR','/tmp/h4_report_matplotlib')
    import matplotlib
    matplotlib.use('Agg');matplotlib.rcParams['svg.hashsalt']='h4_realtime_20261215'
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(17,5.5),layout='constrained')
    names=[m for m in combined if combined[m]['status']=='complete'];x=np.arange(len(names))
    axes[0].bar(x-.15,[combined[m]['rtf']['mean'] for m in names],width=.3,label='Mean')
    axes[0].bar(x+.15,[combined[m]['rtf']['p95'] for m in names],width=.3,label='p95')
    axes[0].axhline(1,color='red',linestyle='--');axes[0].set_title('MRT2 generation RTF');axes[0].legend()
    image_methods=[m for m in names if m!='MRT2'];ix=np.arange(len(image_methods))
    axes[1].bar(ix-.15,[combined[m]['latency_ms']['rvq_apply_ms']['p95'] or np.nan for m in image_methods],width=.3,label='T0 to apply: p95')
    axes[1].bar(ix+.15,[combined[m]['latency_ms']['browser_graph_ms_estimate']['p95'] or np.nan for m in image_methods],width=.3,label='T0 to graph write: p95 estimate')
    axes[1].set_title('Condition update latency (ms)');axes[1].legend(fontsize=8)
    axes[2].bar(x,[combined[m]['gpu'].get('peak_GiB',np.nan) for m in names]);axes[2].set_title('NVML sampled peak VRAM (GiB)');axes[2].axhline(24,color='red',linestyle='--')
    for ax,ms in zip(axes,[names,image_methods,names]):
        ax.set_xticks(np.arange(len(ms)),[LABELS[m] for m in ms],rotation=60,ha='right');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('H4 fixed main: 120 s x 2; image updates every 5 s; headless browser, not physical audio output')
    for ext in ['png','svg']:
        fig.savefig(out/('main_summary.'+ext),dpi=160,**({'metadata':{'Date':None}} if ext=='svg' else {}))
    plt.close(fig)
    total_equal=sum(v['equal'] for v in equivalence['methods'].values())
    lines=['## 実測結果','', '本計測は120秒×2試行、5秒間隔。各方式の全生成フレームを合算して分位点を計算し、試行ごとのp95の平均は使っていない。初回・遅いフレームも含める。','',
        f'固定条件の照合では、ローカルAの全{total_equal}件（Warm-up含む）のRVQ先頭6段が既存H3 Validation Cleanと一致した。全Main試行の元Producer・Session・UI等のソースSHAも相互および現在のファイルと一致する。記録はcondition_equivalence.jsonとreport/original_source_agreement.json。','',
        '### A：静的条件生成（Warm-up後30回）','', '|方式|平均 ms|p50 ms|p95 ms|p99 ms|失敗/試行|','|---|---:|---:|---:|---:|---:|']
    for m in c['local_methods']:
        a=source['A'][m];s=a['latency_ms']
        lines.append(f"|{LABELS[m]}|{fmt(s['mean'])}|{fmt(s['p50'])}|{fmt(s['p95'])}|{fmt(s['p99'])}|{a['failures']}/{a['attempted']}|")
    lines+=['','AはタグEmbeddingを毎回再計算し、Cは実UIのLRUを維持する。Cの方が条件生成の一部が速くても同じキャッシュ条件の比較ではない。初回の値と段階別時間はsummary.jsonのAを参照。Geminiの実API Latencyは未測定。','',
        '### A：初期化と初回条件生成','', '|方式|コンストラクタ/モデル準備 ms|初回条件生成 ms|','|---|---:|---:|']
    for m in c['local_methods']:
        stage=[r for r in events(root/'A'/m) if r['event']=='condition_models_constructed']
        lines.append(f"|{LABELS[m]}|{fmt(stage[0]['load_ms'] if stage else None)}|{fmt(source['A'][m]['first_inference']['latency_ms'])}|")
    lines+=['','MusicCoCaはlazy loadなので、コンストラクタの値だけが全モデルロード時間ではない。VLMのサーバー側ロードと初回推論は初回条件生成に含まれ、APIサーバー内部のload/vision/decodeは今回独立計測していない。DirectのGPUモデル準備は別プロセスのロードを含む。','',
        '### B/C：同時実行の本計測','', '|方式|RTF平均|RTF p50|RTF p95|生成p95 ms|40ms超過率|Peak GiB|','|---|---:|---:|---:|---:|---:|---:|']
    for m,v in combined.items():
        if v['status']!='complete':lines.append(f'|{LABELS[m]}|未測定|—|—|—|—|—|');continue
        lines.append(f"|{LABELS[m]}|{fmt(v['rtf']['mean'],3)}|{fmt(v['rtf']['p50'],3)}|{fmt(v['rtf']['p95'],3)}|{fmt(v['compute_ms']['p95'])}|{v['deadline_miss_rate']*100:.3f}%|{fmt(v['gpu'].get('peak_GiB'))}|")
    lines+=['','JAXメモリ設定は変更せず、Peakは起動/ロードを含む実測。定常占有・GPU利用率・PID別Peakはsummary.jsonのBを参照。','',
        '### B：単独実行と同時実行の比較','',
        '|方式|単独Peak GB|単独Peak GiB|単独定常中央値 GiB|同時Peak GiB|MRT2単独Peakとの差 GiB|同時定常GPU平均 %|',
        '|---|---:|---:|---:|---:|---:|---:|']
    baseline=combined.get('MRT2',{}).get('gpu',{}).get('peak_GiB')
    for m in c['local_methods']:
        a=source['A'][m];g=a['gpu'];steady=a['steady_gpu'];v=combined[m]
        coexist=v.get('gpu',{});sg=coexist.get('steady_after_first_condition',{})
        peak=coexist.get('peak_GiB');median=steady.get('used_bytes_distribution',{}).get('p50')
        lines.append(f"|{LABELS[m]}|{fmt(g.get('peak_GB'))}|{fmt(g.get('peak_GiB'))}|{fmt(median/2**30 if median is not None else None)}|{fmt(peak)}|{fmt(peak-baseline if peak is not None and baseline is not None else None)}|{fmt(sg.get('gpu_percent',{}).get('mean'))}|")
    idle=source['B'].get('idle',{})
    mock=source['A'].get('V1_mock',{}).get('gpu',{})
    lines += ['',f"アイドルPeakは{fmt(idle.get('peak_GB'))} GB / {fmt(idle.get('peak_GiB'))} GiB。Gemini応答をローカルで再利用するAPIなしの条件処理はPeak {fmt(mock.get('peak_GiB'))} GiBであり、Gemini実APIとMRT2の同時実行は未測定。",
        '単独の定常区間はWarm-up後の標本区間、同時実行の定常区間は最初の条件適用後から試行終了まで。プロセス別Peakと実サンプル間隔は元JSONに保存。Peak同士の差はシステム占有の差であり、モデル固有の必要量ではない。NVMLの目標50msサンプリングより短い瞬間Peakは保証しない。','',
        '### 条件反映・音声連続性','', '|方式|適用/入力|再生追跡/入力|T0→T3 p50/p95 ms|T0→T5 p50/p95 ms（推定）|サーバー不足回数|Worklet Underrun|','|---|---:|---:|---:|---:|---:|---:|']
    for m,v in combined.items():
        if v['status']!='complete':continue
        a=v['latency_ms']['rvq_apply_ms'];b=v['latency_ms']['browser_graph_ms_estimate']
        lines.append(f"|{LABELS[m]}|{v['applied']}/{v['submitted']}|{v['played']}/{v['submitted']}|{fmt(a['p50'])} / {fmt(a['p95'])}|{fmt(b['p50'])} / {fmt(b['p95'])}|{v['server_underruns']}|{v['browser_underruns']}|")
    lines+=['','MRT2単独は画像更新を行わないので条件Latencyは未測定。T0→T5はソフトウェア上の推定再生処理Latencyで、スピーカーの出音ではない。','',
        '### 大きな遅延とCold startを隠さないための補助値','', '|方式|T0→T3最大 ms|T0→T5最大 ms（推定）|HTTP upload失敗|','|---|---:|---:|---:|']
    for m,v in combined.items():
        if v['status']=='complete' and m!='MRT2':lines.append(f"|{LABELS[m]}|{fmt(v['latency_ms']['rvq_apply_ms']['max'])}|{fmt(v['latency_ms']['browser_graph_ms_estimate']['max'])}|{v['upload_errors']}|")
    lines+=['','Mainの最初の画像はモデルロードやタグキャッシュMissを含み得る。p95だけで最悪時遅延を表さない。30回の静的計測と48更新のLatencyは限られた固定画像系列の記述統計で、p99の安定した推定や全入力への一般化を保証しない。','',
        '|方式|Backend不足 ms|Worklet不足/再buffering ms|書込Timeout|待機画像置換|条件エラー|state初期化/試行|','|---|---:|---:|---:|---:|---:|---|']
    for m,v in combined.items():
        if v['status']=='complete':lines.append(f"|{LABELS[m]}|{fmt(v['server_missing_ms'])}|{fmt(v['browser_missing_rebuffer_ms'])}|{v['write_timeouts']}|{v['queue_replaced']}|{v['condition_errors']}|{v['state_initializations_per_trial']}|")
    lines+=['','### 音声フレームの欠落と順序','',
        '|方式|送信Frame ID内部欠番|再生Frame ID内部欠番|送信/再生の順序異常|未再生の送信済Frame（終了時末尾を含む）|',
        '|---|---:|---:|---:|---:|']
    for m,v in combined.items():
        if v['status']=='complete':lines.append(f"|{LABELS[m]}|{v['sent_internal_gaps']}|{v['played_internal_gaps']}|{v['sent_order_errors']} / {v['played_order_errors']}|{v['unplayed_sent_frames_including_shutdown_tail']}|")
    lines+=['','Audio CLIP、Audio ImageBind、Text CLIPは初回Main試行でのみWorklet UnderrunとFIFO書込Timeoutを観測し、送信/再生Frame IDにもそれぞれ2/1/1件の内部欠番があった。平均RTFが1未満でも音声連続性が完全とはいえない。終了時末尾を含む未再生数は内部欠番と別に示す。原因の切り分けは未完了であり、次段階で初回条件適用周辺のイベントループ・FIFO待ち・送信時刻を調べる。','']
    failures=[r for r in inventory['cases'] if r['status']!='complete']
    oom=[r for r in inventory['cases'] if r.get('oom_message_detected')]
    overhead=record['overhead']
    lines+=['',f"Mainの失敗試行は{len(failures)}件、OOMメッセージ検出は{len(oom)}件。失敗はmain_orchestration.jsonと元のlaunch/torchログに保持。Pilotの旧共有GPUガードによる初期化失敗もpilot_orchestration.jsonに保持している。",'',
        '### 計測負荷・PCM同一性','',f"元Producerを使う計測OFF対照と計測ONの最初の10フレームのPCM SHA一致：{overhead['first_10_frames_bitwise_equal']}。元の10秒移動平均生成時間の平均はOFF {fmt(overhead['off']['rolling_10s_generation_ms'])} ms、ON {fmt(overhead['on']['rolling_10s_generation_ms'])} ms。独立試行なので差には実行間変動も含まれる。",'',
        '### 図と機械可読データ','',
        '![H4本計測](../outputs/evaluation/h4_realtime_20261215_01/report/main_summary.png)','',
        '- 全体集計：`outputs/evaluation/h4_realtime_20261215_01/summary.json`',
        '- 本計測の統合集計・入力SHA：同`report/review.json`',
        '- 更新単位の時刻/遅延：同`report/updates.csv`',
        '- 試行単位の全統計：同`trials.csv`',
        '- 元イベント/Manifest/コードスナップショット：同`A/`、`B/`、`C/`',
        '- SVG図：同`report/main_summary.svg`','',
        '### 残る確認','',
        'Gemini実APIを含むA/B/Cは利用者実行が必要。HeadlessのAudioWorklet処理は自動確認したが、利用者の実ブラウザ・ネットワーク・音声デバイスでの確認は別途行う。次段階ではGeminiを同じ固定系列で測定し、必要に応じて実ブラウザで同じH4パネルを起動する。H3 Test150は引き続き保留である。','']
    same=root/'overhead/same_process_equivalence.json'
    if same.exists():
        v=read(same)
        lines+=['### 同一MRT2インスタンスでの追加一致検証','',
            '別プロセス間のPCMは第2フレーム以降で一致せず、その比較だけでフックの影響を判定できない。そこで同一のパラメータ・コンパイル済み実行関数を保持した1インスタンス内で、元Producerと計測Producerをそれぞれ50フレームずつ2回実行した。これは出力一致の検証専用で、Latency/RTFには集計していない。',
            f"同一インスタンス内の全比較のビット一致：**{v['all_equal']}**。詳細：`overhead/same_process_equivalence.json`。プロセスをまたいだ音声のビット単位の再現性は今回保証しない。",'']
    doc=ROOT/'docs/h4_realtime_preparation_20261215.md'
    prefix=doc.read_text().split('## 実測結果')[0]
    doc.write_text(prefix+'\n'.join(lines))
    atomic(out/'files.json',{'review_sha256':digest(out/'review.json'),'source_script_sha256':digest(__file__),
        'files':{name:digest(out/name) for name in ['main_summary.png','main_summary.svg','updates.csv'] if (out/name).exists()},
        'report_sha256':digest(doc)})
    print('Final report:',doc)
    print(json.dumps({m:{k:v.get(k) for k in ['status','submitted','applied','played','server_underruns','browser_underruns']} for m,v in combined.items()}))


if __name__=='__main__':main()
