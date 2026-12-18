"""Saved-output reports and scientific figures; no model inference."""
from pathlib import Path
import os
import numpy as np
from evaluation.h1.common import ROOT, atomic, read, digest
from evaluation.h1.metrics.pipeline import verify_complete
from .data import OUT, PILOT, plan, verify_signed


def number(v, digits=4):
    return '—' if v is None else f'{v:.{digits}f}'


def mean(v, metric):
    r=v['metrics'].get(metric)
    return r['mean'] if r else None


def interval(v):
    return '—' if not v else '['+', '.join(number(x) for x in v['ci95_group_bootstrap'])+']'


def figures(cal, aud, sensitivities):
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'figures/matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=OUT/'figures'
    folder.mkdir(exist_ok=True,parents=True)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,kind in zip(axes[0],('genre','instrument')):
        x=np.arange(7)
        for name,data,color in [('Calibration',cal,'#0072b2'),('Audit',aud,'#d55e00')]:
            t=data['summary'][kind+'/strict']['thresholds']
            ax.plot([r['threshold'] for r in t],[r['annotation_recall_micro'] for r in t],'-o',label=name,color=color)
        ax.set(title=kind+' strict: annotation recall',xlabel='Threshold',ylabel='Micro annotation recall',ylim=(0,1))
        ax.legend()
    for ax,kind in zip(axes[1],('genre','instrument')):
        for name,data,color in [('Calibration',cal,'#0072b2'),('Audit',aud,'#d55e00')]:
            t=data['summary'][kind+'/strict']['thresholds']
            ax.plot([r['threshold'] for r in t],[r['prediction_count_mean'] for r in t],'-o',label=name,color=color)
        ax.set(title=kind+' strict: prediction count',xlabel='Threshold',ylabel='Mean predicted labels')
    for ax in axes.flat: ax.grid(alpha=.2)
    fig.savefig(folder/'thresholds.svg'); fig.savefig(folder/'thresholds.png',dpi=140); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    keys=['baseline']+list(sensitivities)
    for ax,kind in zip(axes,('genre','instrument')):
        base=cal['summary'][kind+'/strict']
        values=[mean(base,'positive_score')]+[mean(v['summary'][kind+'/strict'],'positive_score') for v in sensitivities.values()]
        # Overall Calibration baseline includes siblings; paired differences are the fair sensitivity comparison.
        delta=[0]+[v['paired_difference_vs_baseline'][kind+'/strict']['positive_score']['mean'] for v in sensitivities.values()]
        ci=[(0,0)]+[v['paired_difference_vs_baseline'][kind+'/strict']['positive_score']['ci95_group_bootstrap'] for v in sensitivities.values()]
        err=np.asarray([[d-lo,hi-d] for d,(lo,hi) in zip(delta,ci)]).T
        ax.errorbar(range(len(keys)),delta,yerr=err,fmt='o',capsize=4,color='#0072b2')
        ax.axhline(0,color='gray',linewidth=.8)
        ax.set_xticks(range(len(keys)),keys,rotation=35,ha='right')
        ax.set(title=kind+': paired sensitivity (Calibration only)',ylabel='Annotated score delta vs same-source baseline')
        ax.grid(alpha=.2)
    fig.savefig(folder/'sensitivity.svg'); fig.savefig(folder/'sensitivity.png',dpi=140); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,kind in zip(axes,('genre','instrument')):
        for name,data,color in [('Calibration',cal,'#0072b2'),('Audit',aud,'#d55e00')]:
            values=data['summary'][kind+'/strict']['positive_score_distribution']
            ax.hist(values,bins=np.linspace(0,1,26),alpha=.45,density=True,label=name,color=color)
        ax.set(title=kind+': annotated native scores',xlabel='Sigmoid score',ylabel='Density')
        ax.legend()
    fig.savefig(folder/'score_distributions.svg'); plt.close(fig)


def report():
    config=plan()
    verify_complete(PILOT,read(PILOT/'complete.json'))
    candidate=verify_signed(read(OUT/'label_mapping/candidate_protocol.json'))
    completion=read(OUT/'audit/complete.json')
    if completion['candidate_sha']!=candidate['sha256']:
        raise ValueError('Audit candidate mismatch')
    for name,sha in completion['files'].items():
        if digest(OUT/name)!=sha: raise ValueError('Audit result checksum changed')
    cal=read(OUT/'reports/calibration_baseline.json')
    aud=read(OUT/'audit/metrics.json')
    sens=read(OUT/'reports/sensitivity.json')
    existing=read(OUT/'reports/existing_relative.json')
    wiring=read(OUT/'preflight/wiring_check.json')
    figures(cal,aud,sens)
    lines=['# AGENTS23：Genre・Instrument評価規約のValidation検証（2026-12-02）','',
           'Validationの元音源を拡張し、注釈一致・分類器の出力バイアス・音声区間・gain・閾値を切り分けた。Test、MRT2生成、Projection学習、Freezeは実行していない。正式Configと既存Pilotは保持した。','',
           '## 1. データとCalibration / Auditの分離','',
           f"対象はValidation全625音源・313注釈グループ。Calibration={config['split_counts']['calibration']}音源/{config['group_counts']['calibration']}グループ、Audit={config['split_counts']['audit']}音源/{config['group_counts']['audit']}グループ。",'',
           'Seed=20261202。ジャンル別にグループを並べて固定乱数で約60%をCalibrationへ割り当て、既知Pilot10件の注釈グループ全体（兄弟音源も含む）をCalibrationへ固定した。音声予測を見る前にIDと規則を保存し、同じグループは両分割に跨がらない。ジャンルが1グループしかない場合など、両方で評価できない層は支援数を明示する。','',
           f"感度分析はCalibration各グループの辞書順最小IDを1つ選ぶ固定{len(config['sensitivity_ids'])}音源。兄弟の相関と計算量を抑えるためで、スコアによる選別はない。既存10件のベクトル相対比較は観測済みCalibrationの探索結果であり、Auditとして扱わない。",'',
           f"計画SHA：`{config['sha256']}`。候補規約SHA：`{candidate['sha256']}`。候補を保存した後にAuditの推論・集計を開始し、一度完了したAuditはChecksum検証だけで再利用する。Audit後のCalibration再調整をCLIで拒否する。",'',
           '分割・ID：[plan.json](../outputs/evaluation/h1_tag_metrics_review_01/splits/plan.json)。注釈グループ単位bootstrap2000回で95% CIを計算する。平均は音源単位、Recallのmicroは対応注釈正例単位。未対応注釈を誤答0に置き換えない。','',
           '## 2. モデルの入出力と公式仕様','',
           '公式[Genre Metadata](https://essentia.upf.edu/models/classification-heads/mtg_jamendo_genre/mtg_jamendo_genre-discogs-effnet-1.json)と[Instrument Metadata](https://essentia.upf.edu/models/classification-heads/mtg_jamendo_instrument/mtg_jamendo_instrument-discogs-effnet-1.json)のラベル順序・1280次元入力・Sigmoid出力87/40次元に既存実装が一致する。', '',
           '[Discogs-EffNet Metadata](https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.json)の`PartitionedCall:1`は1280次元Embeddingで、`:0`の400クラス予測ではない。[公式Predictor](https://essentia.upf.edu/reference/std_TensorflowPredictEffnetDiscogs.html)と同じ16kHz mono入力を用い、Headは`model/Placeholder`→`model/Sigmoid`、時間パッチの算術平均、二重Sigmoid/Softmaxなし。', '',
           f"既知Pilotの1音源をこのTensor接続で独立に再推論した最大誤差：{max(wiring['independent_reinference_vs_saved_pilot_max_abs_error'].values()):.3g}。Checkpointを変更していない。これは既存結果の再現確認であり、分類精度の証明ではない。",'',
           '公式MonoLoader例には明示的なgain/RMS正規化がなく、共通gain=0.125は本研究側の規約。公式Loaderのリサンプルと本研究のSciPy Kaiser5は同一処理とは主張しない。振幅をクリップせず、安全範囲を確認して感度を検証した。','',
           '## 3. 厳密対応とファミリー対応','',
           'A（strict）は表記一致と明示的同義語のみ。Drum & Bass→drumnbass、Drum kit→drums、Rhodes piano→rhodes、Violin/fiddle→violin等を許容する。B（family）は既存対応を橋渡しにし、固定した互いに重ならないクラス群内の最大Scoreを使う独立の粗粒度proxy。公式の階層分類器ではない。','',
           'Piano/Electric Piano/Rhodesはstrictで区別し、familyでpiano_keyboardにまとめる。Acoustic/Electric Guitar、Bass/Double Bass、Violin/Strings/Cello、Drums/Drum Machine/Percussionも同様に粗粒度と細粒度を分離する。Synthとpadはsynth familyだが、pianoとは別。Lead/Supportingは注釈上の存在を別集計し、演奏上の役割は推定しない。','',
           'Nu-Jazz→jazzはfamilyでのみ許容。New Age/Soundtrack/Downtempo/IDMはnative strict対応を保持。Chiptuneはnative未対応で、familyに限ってelectronic。Drone/Noveltyは不確かな対応を強制せず未対応。familyはクラス数・支援数・最大値poolingの選択肢が変わり、strictと同じ正解率として比較しない。両対応表は[label_mapping](../outputs/evaluation/h1_tag_metrics_review_01/label_mapping/)へ理由と未対応語を保存した。','',
           '## 4. Referenceでの一致：CalibrationとAudit','',
           '| 分割 | 種類/対応 | 対応音源/全体 | 注釈正例数 | Score平均 | Any-hit@1 | Any-hit@3 | Any-hit@5 | Micro Recall@5 | 平均順位 | 順位Percentile ↑ |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,data in [('Calibration',cal),('Audit',aud)]:
        for kind in ('genre','instrument'):
            for definition in ('strict','family','legacy'):
                v=data['summary'][kind+'/'+definition]
                lines.append('| '+name+' | '+kind+'/'+definition+' | '+f"{v['eligible']}/{v['images']} | {v['mapped_positive_occurrences']} | "+' | '.join(number(x) for x in [mean(v,'positive_score'),mean(v,'any_hit@1'),mean(v,'any_hit@3'),mean(v,'any_hit@5'),v['micro']['recall@5'],mean(v,'mean_rank'),mean(v,'rank_percentile')])+' |')
    lines += ['', '順位は全クラス内の同順位mid-rank、Percentile=1−(rank−1)/(クラス数−1)で1が最良。Top-kはScore降順・同点時は固定ラベル順。Any-hit@5は少なくとも1正解した音源割合、Micro Recall@5は対応注釈楽器全体の検出割合である。legacyはAGENTS21対応表そのままの比較用。','',
              '### 正対応注釈Scoreと非対応対照','',
              '| 分割 | 種類/対応 | 正対応−非対応Score | 95% CI | Recall@5の対応−非対応 | 95% CI |','|---|---|---:|---|---:|---|']
    for name,data in [('Calibration',cal),('Audit',aud)]:
        for key,v in data['summary'].items():
            if key.endswith('/legacy'): continue
            a=v['metrics'].get('paired_minus_nonmatching'); b=v['metrics'].get('recall@5_paired_minus_nonmatching')
            lines.append(f"| {name} | {key} | {number(a['mean']) if a else '—'} | {interval(a)} | {number(b['mean']) if b else '—'} | {interval(b)} |")
    lines += ['', '対照は別注釈グループ、かつ対応ラベル集合が異なる他音源の予測を、同じ注釈ラベルで測った平均。楽器が一部共通することや、別注釈でも実際の音が似ることはあり得る。音楽的な完全不正解・確認済み不在ラベルではない。Score差が正でも絶対的なジャンル/楽器検出精度が高いとは限らない。','',
              '### ジャンル別の差（native strict）','',
              '| MUSE Genre | Cal対象/全体 | Cal Score | Cal Top-5 | Audit対象/全体 | Audit Score | Audit Top-5 |','|---|---:|---:|---:|---:|---:|---:|']
    cg=cal['summary']['genre/strict']['by_muse_genre']; ag=aud['summary']['genre/strict']['by_muse_genre']
    for label in sorted(set(cg)|set(ag)):
        a,b=cg.get(label,{}),ag.get(label,{})
        lines.append(f"| {label} | {a.get('eligible',0)}/{a.get('images',0)} | {number(a.get('positive_score'))} | {number(a.get('any_hit@5'))} | {b.get('eligible',0)}/{b.get('images',0)} | {number(b.get('positive_score'))} | {number(b.get('any_hit@5'))} |")
    lines += ['', '### Instrument：Lead / Supporting','',
              '| 分割/対応 | Lead Score | Lead平均Recall@5 | Lead Micro Recall@5 | Supporting Score | Supporting平均Recall@5 | Supporting Micro Recall@5 |','|---|---:|---:|---:|---:|---:|---:|']
    for name,data in [('Calibration',cal),('Audit',aud)]:
        for definition in ('strict','family'):
            v=data['summary']['instrument/'+definition]
            lines.append('| '+name+'/'+definition+' | '+' | '.join(number(x) for x in [mean(v,'lead_positive_score'),mean(v,'lead_recall@5'),v['role_micro_recall@5']['lead'],mean(v,'supporting_positive_score'),mean(v,'supporting_recall@5'),v['role_micro_recall@5']['supporting']])+' |')
    lines += ['', '楽器別支援数、Scoreの平均・中央値・SD・CI、順位、Recall@3/5/10、個々の注釈Scoreは機械可読の集計JSONとCSVに保存した。全クラスの正例・予測数は閾値表にも含む。','',
              '## 5. 分類器のTop-1分布','', '| 分割 | 種類 | 多いTop-1（件数） |','|---|---|---|']
    for name,data in [('Calibration',cal),('Audit',aud)]:
        for kind in ('genre','instrument'):
            values=data['summary'][kind+'/strict']['prediction_top1_distribution']
            top=sorted(values.items(),key=lambda p:(-p[1],p[0]))[:8]
            lines.append('| '+name+' | '+kind+' | '+', '.join(f'{k}={v}' for k,v in top)+' |')
    lines += ['', 'この分布には注釈未対応の音源も含む。classical等への集中を生成モデル側のジャンル再現性能と混同しない。元音源の実際の音、モデルの学習ドメイン、区間、gainを完全に分離するには人手の音楽注釈等が別途必要。','',
              '## 6. 音声区間と固定gainの感度（Calibrationのみ）','',
              '| 条件 | 対応音源数 | Genre Score差 [95% CI] | Genre平均順位差 | Genre Top-1変化率 | Instrument Score差 [95% CI] | Instrument平均Recall@5差 |','|---|---:|---|---:|---:|---|---:|']
    for name,v in sens.items():
        g=v['paired_difference_vs_baseline']['genre/strict']; i=v['paired_difference_vs_baseline']['instrument/strict']
        lines.append(f"| {name} | {v['images']} | {number(g['positive_score']['mean'])} {interval(g['positive_score'])} | {number(g['mean_rank']['mean'])} | {number(g['top1_changed']['mean'])} | {number(i['positive_score']['mean'])} {interval(i['positive_score'])} | {number(i['recall@5']['mean'])} |")
    lines += ['', '同じ音源のbaselineからの差であり、音源ごとに良い区間を選んでいない。middle/endは長さから決める20秒、first60は先頭60秒、gainは先頭20秒で0.0625/0.25。短い音源や安全範囲を超える入力はその条件から明示的に除外し、Paddingやclippingで補正しない。', '',
              '除外数：'+', '.join(k+'='+str(len(v['skipped'])) for k,v in sens.items())+'。長いReferenceで改善してもGeneratedが20秒なので同じ主評価条件にはできない。gainを変えてRecallが上がるだけでは採用せず、元音源と生成音に別のgainを適用しない。既存の先頭20秒・共通0.125は維持候補とした。','',
              '![感度分析](../outputs/evaluation/h1_tag_metrics_review_01/figures/sensitivity.png)','',
              '## 7. 閾値別の挙動（native strict）','',
              '| 分割/種類 | 閾値 | 予測数平均 | 空予測音源 | 注釈検出/正例 | 注釈Micro Recall | 未注釈予測数（対応音源のみ） |','|---|---:|---:|---:|---:|---:|---:|']
    for name,data in [('Calibration',cal),('Audit',aud)]:
        for kind in ('genre','instrument'):
            for t in data['summary'][kind+'/strict']['thresholds']:
                lines.append(f"| {name}/{kind} | {t['threshold']} | {number(t['prediction_count_mean'],2)} | {t['zero_predictions']} | {t['annotation_hits']}/{t['annotation_positives']} | {number(t['annotation_recall_micro'])} | {t['unannotated_predictions_on_supported_rows']} |")
    lines += ['', 'Auditの閾値表はCalibration前に列挙した同一の診断用候補であり、Auditから閾値を再選択していない。低い閾値でRecallが改善しても予測数が増える。未注釈予測を確認済みFalse Positiveとは呼べず、Precision/F1を最大化する設定選択は行っていない。0.5は診断値として保持し、性能の主結論に使わない。','',
              '![閾値と予測数](../outputs/evaluation/h1_tag_metrics_review_01/figures/thresholds.png)','',
              '## 8. ReferenceとGeneratedの相対比較（保存済みPilot10件）','',
              '| 種類/方式 | 正対応Cosine | 対応−非対応Cosine | 95% CI |','|---|---:|---:|---|']
    for key,v in existing.items():
        lines.append(f"| {key} | {number(v['paired_cosine']['mean'])} | {number(v['paired_minus_nonmatching']['mean'])} | {interval(v['paired_minus_nonmatching'])} |")
    lines += ['', '上表は既存予測ベクトルを用いた全非対応グループ平均との差。Cosineが高いだけでは共通バイアスの可能性があるため差を併記した。対応注釈ScoreのGenerated−Reference差は後掲CSVにも保存する。Score差やCosineを音楽品質・画像適合性の直接指標と呼ばない。Direct方式の順位を根拠に候補規約を選んでいない。','',
              '## 9. 候補規約とAuditによる確認','',
              'A=主評価、B=補助評価、C=本評価の性能指標には不採用（診断保存は可）。今回の不完全注釈だけで主評価Aを確立できたとは扱わない。候補BはCalibrationで20グループ以上が対応し、正対応−非対応の群bootstrap CI下限が正の場合に限定した。この基準は普遍的な精度基準ではなく、保守的な候補採否規則。候補はAudit前に署名保存し、Auditで対照差が再現しなければCへ下げ、閾値・mapping・gainを再調整しない。','',
              '| 指標 | Calibration候補 | Auditの対照差 [95% CI] | 本評価での推奨 | 注意点 |','|---|---|---|---|---|']
    final={}
    for name,v in candidate['recommendations'].items():
        key,metric=name.rsplit('/',1)
        if metric=='Recall-F1@threshold':
            tier='C'; evidence=None
        else:
            contrast='paired_minus_nonmatching' if metric=='Score' else 'recall@5_paired_minus_nonmatching'
            evidence=aud['summary'][key]['metrics'].get(contrast)
            tier='B' if v['tier']=='B' and evidence is not None and evidence['ci95_group_bootstrap'][0]>0 else 'C'
        final[name]={'calibration_tier':v['tier'],'recommendation':tier,'audit_evidence':evidence}
        desc='不完全ラベル・粗粒度は別集計。Any-hitだけで再現性能を判断しない。' if metric!='Recall-F1@threshold' else '閾値候補は診断用。Precision/F1の真の検出性能は未確立。'
        text='—' if evidence is None else number(evidence['mean'])+' '+interval(evidence)
        lines.append(f"| {name} | {v['tier']} | {text} | {tier} | {desc} |")
    lines += ['', 'Reference予測ベクトル類似度はPilot10件のみの補助解析としてB。拡張Auditには新しい生成音がないため、その集団での相対比較の再現性は未確認。ジャンル同定・楽器再現の主指標Aとはしない。', '',
              'Any-hit@5は直感的な補助記述に残せるが、多ラベル楽器の主指標の代わりにしない。Top-k Coverage/Recall@kと注釈Scoreを対応割合・クラス別支援数・対照差付きで併記する。familyで数値が上がっても細粒度精度の改善とは解釈しない。', '',
              'Candidate Config：[audio_metrics_candidate_agents23.json](../evaluation/h1/tag_review/audio_metrics_candidate_agents23.json)。正式Configへは反映していない。対応表を含むcandidateの実際の統合は利用者確認後の別作業とする。','',
              '## 10. FAD・CLAP・VA・KLへの影響と未解決事項','',
              'FAD・CLAP・VA・KLのモデル/計算規約・音量規約は変更していない。もし全評価のgainや区間を正式変更するなら、それらの特徴量と比較値も変わり得るため、新しい契約・キャッシュ・Validation確認が必要。今回のタグ感度条件は共通評価へ流用しない。FADtk全処理との完全一致は依然未検証。DEAMの中央への圧縮と目標VA距離/参照推定VA距離の分離方針も維持する。','',
              '元音源が意図されたジャンル・楽器を十分表すかは、本検証だけで判定できない。学習ドメイン差・冒頭イントロ・音量・細粒度注釈・クラス体系を完全には分離できない。新しいモデルや重みは追加していない。分類器の妥当性が限定的である事実を、閾値を下げたり対応を広げたりして隠さない。','',
              'Main前に、利用者がB/Cの採用案、対応可能範囲、先頭20秒/共通gainの維持、閾値の診断扱いを確認する。その後に必要な正式Config対応を別途実装・検証し、7方式と評価条件をTest結果を見る前に確定する。FreezeとTest625件評価は今回は実行しない。','',
              '## 11. 出力・再実行','',
              '入口：`scripts/run_h1_tag_metrics_review.sh`。順序：`--preflight` → `--analyze-existing` → `--run-reference-validation`（Calibration） → `--analyze-sensitivity` → `--select-candidate` → `--audit` → `--report`。既存モデル専用環境を再利用し、CPU実行、重みダウンロードなし。', '',
              '主要ファイル：[Calibration集計](../outputs/evaluation/h1_tag_metrics_review_01/reports/calibration_baseline.json)、[Audit集計](../outputs/evaluation/h1_tag_metrics_review_01/audit/metrics.json)、[Calibration個票CSV](../outputs/evaluation/h1_tag_metrics_review_01/reports/calibration_per_sample.csv)、[Audit個票CSV](../outputs/evaluation/h1_tag_metrics_review_01/audit/per_sample.csv)、[感度集計](../outputs/evaluation/h1_tag_metrics_review_01/reports/sensitivity.json)。source SHA・モデルSHA・前処理区間/gain・実装SHA・環境・個票ID・グループを出力とキャッシュに記録した。', '',
              'Audit完了後の`--audit`は再評価せずChecksum確認のみ。完了後のCalibration再検討は同じ実験へ混ぜず、必要なら新しい研究計画と独立確認データが必要。保存済みNPZを再利用し、破損時は黙って上書きせず停止する。']
    path=ROOT/'docs/h1_tag_metrics_review_20261202.md'
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    atomic(OUT/'reports/recommendations.json',{'candidate_sha':candidate['sha256'],'recommendations':final})
    verify_complete(PILOT,read(PILOT/'complete.json'))
    return {'status':'complete','report':str(path),'candidate_only':True,'formal_config_unchanged':True,'test_access':'none','freeze':False}
