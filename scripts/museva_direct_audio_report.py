"""Numerical report workers; comparisons explicitly retain their own spaces."""
from pathlib import Path
import json
import numpy as np

from projection.direct_text_data import read, save, digest

ROOT=Path(__file__).resolve().parents[1]


def improvement(item,mean):
    m,b=item['embedding'],mean['embedding']
    return {"mse_reduction_from_own_mean":1-m['mse']/b['mse'] if b['mse'] else None,
            "cosine_gain_from_own_mean":m['cosine']-b['cosine'],
            "centered_cosine":m.get('centered_cosine'),"variance_ratio":m['variance_ratio']}


def comparison(c,root):
    textroot=(ROOT/c['phase1']).resolve()
    audio=read(root/'evaluation/embedding/metrics.json');rvq=read(root/'evaluation/rvq/metrics.json')
    text=read(textroot/'evaluation/text/text_metrics.json');mapper=read(textroot/'evaluation/mapper/mapper_metrics.json')
    from projection.direct_text_data import load_dataset
    td=load_dataset(textroot/'dataset_audit/dataset.json')
    if (text['dataset_fingerprint']!=td['fingerprint'] or mapper['dataset_fingerprint']!=td['fingerprint'] or
        mapper['text_metrics_sha256']!=digest(textroot/'evaluation/text/text_metrics.json') or
        text['output_space']!='musiccoca_text_raw' or audio['space']!='musiccoca_audio'):
        raise ValueError('Audio/Text comparison dataset/space/source mismatch')
    ar=read(root/'evaluation/embedding/val_rows.json')
    if [r['id'] for r in ar]!=[r['id'] for r in td['rows'] if r['split']=='val']:
        raise ValueError('Audio/Text Validation image order differs')
    result={'comparison_policy':'Compare improvements over each space own Mean; no absolute Audio/Text MSE/Cosine/RVQ ranking',
        'counts':{'audio_train':audio['splits']['train']['oracle']['embedding']['count'],
                  'text_train':text['splits']['train']['oracle']['embedding']['count'],'val':len(ar),'test':0},
        'audio':{},'text':{},'text_mapper':mapper['conditions'],
        'audio_rvq':rvq['splits']['val'],'audio_latency':read(root/'evaluation/latency.json'),
        'text_latency':read(textroot/'evaluation/latency.json'),
        'historical_art2mus_own_val_variance_ratio':{'clip':.10743,'imagebind':.13824},
        'historical_note':'Different validation distribution; use old-vs-new MUSE Val below for controlled targets',
        'spaces':{'audio':'Raw Audio768 -> RVQ; no L2/Mapper; 3x10s average',
                  'text':'Raw Text768 -> Mapper Seed0 -> per-vector Unit -> RVQ; full music_tags'},
        'files':{str(p):digest(p) for p in (textroot/'evaluation/text/text_metrics.json',textroot/'evaluation/mapper/mapper_metrics.json',textroot/'evaluation/latency.json')}}
    for space,metrics,mean in (('audio',audio['splits']['val'],'mean_audio'),('text',text['splits']['val'],'mean_text')):
        for name,item in metrics.items():
            result[space][name]={'embedding':item['embedding'],'own_mean_improvement':improvement(item,metrics[mean])}
    save(root/'comparison/comparison.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for kind in ('clip','imagebind'):
        h=read(root/kind/'history.json')
        axes[0].plot([r['epoch'] for r in h],[r['train_loss'] for r in h],label=kind+' Train')
        axes[0].plot([r['epoch'] for r in h],[r['val_loss'] for r in h],label=kind+' Val')
    axes[0].set(xlabel='Epoch',ylabel='Raw Audio MSE + 0.1 cosine loss');axes[0].legend()
    for offset,space in ((-.18,'audio'),(.18,'text')):
        axes[1].bar(np.arange(2)+offset,[result[space][k]['own_mean_improvement']['mse_reduction_from_own_mean'] for k in ('clip','imagebind')],width=.35,label=space)
    axes[1].set_xticks([0,1],['CLIP','ImageBind']);axes[1].set_ylabel('MSE reduction vs own-space Mean (descriptive)');axes[1].legend()
    fig.tight_layout();fig.savefig(root/'comparison/learning_and_mean.png',dpi=160);plt.close(fig)
    return result


def fmt(v):return '未定義' if v is None else f'{v:.6g}' if isinstance(v,(int,float)) else str(v)


def report(c,root,path):
    x=read(root/'comparison/comparison.json');a=read(root/'evaluation/embedding/metrics.json')
    static=read(root/'audit/static.json');decoded=read(root/'audit/decode/full.json')
    ds=read(root/'audit/dataset.json');rvq=read(root/'evaluation/rvq/metrics.json')
    lines=['# MUSE-VA Direct-Audio 数値評価','',
        '## 1. 目的・構成','',
        'Frozen CLIP/ImageBind → 新規MLP → MusicCoCa Raw Audio768 → RVQ。Mapper・Unit正規化・Contrastiveなし。Test未使用。音楽生成と知覚評価は別工程。','',
        '## 2. Art2Musとの共通点・変更点','',
        'MLP hidden1024/GELU/dropout0.1、AdamW LR1e-4/WD1e-4、batch64、最大50epoch、patience10、schedulerなし、Seed42、MSE+0.1Cosine。旧モデルからのFine-tuningなし。','',
        'データをMUSE-VAへ変更。ユーザー承認済みの30秒未満Train4ペアだけ除外しTrain5000/Val625。公開Splitと元ファイルは変更しない。Art2MusはTrain7997/Val1000のため同じepochでも更新回数が異なる。Text実験のTrain5004とも4件差がある。','',
        '## 3. データ監査','',
        '静的監査: `'+json.dumps({k:v for k,v in static.items() if k not in ('excluded_short_train_pairs','pending_run_checks')},ensure_ascii=False)+'`','',
        f"全波形監査: {decoded['status']}。極小音量{decoded['very_quiet_count']}、振幅1以上の音声{decoded['overrange_count']}。無断の修正・追加除外なし。",'',
        'Byte重複: `'+json.dumps({k:v for k,v in decoded['byte_duplicates'].items() if k!='groups'})+'`。PCM重複: `'+json.dumps({k:v for k,v in decoded['pcm_duplicates'].items() if k!='groups'})+'`。詳細はaudit/decode。','',
        '除外ID: '+', '.join('`'+r['id']+'`' for r in ds.get('excluded_rows',[])), '',
        '## 4. Audio教師仕様','',
        'soundfile既定float64デコード→Waveform float32→元レートで先頭30秒切出し→channel平均float32→resampy kaiser_best16k→0–10/10–20/20–30秒。MusicCoCa Audio Preprocessor/EncoderのRaw float32出力3本をnp.mean(axis=0)で算術平均。L2・Mapperなし。既存embed処理を再利用。Teacher/model SHAはcaches/audio/manifest.json。','',
        '## 5. 教師分布','']
    for split in ('train','val'):
        lines+=['- '+split+': `'+json.dumps(a['splits'][split]['oracle']['distribution'])+'`']
    lines+=['','## 6. 学習履歴','', '| Model | Best epoch | Last epoch | Best Val loss | Epoch seconds | SHA256 |','|---|---:|---:|---:|---:|---|']
    for kind in ('clip','imagebind'):
        s=read(root/kind/'summary.json')
        lines+=['| '+' | '.join(map(fmt,[kind,s['best_epoch'],s['last_epoch'],s['best_val_loss'],s['epoch_seconds'],s['best_sha256']]))+' |']
    lines+=['','学習曲線: `'+str(root/'comparison/learning_and_mean.png')+'`。W&B状態は各summary.jsonに記録。','',
            '## 7. Train / Validation再現性能','',
            '| Split | Model | MSE | Cosine | Centered cosine | L2 | Norm RMSE | Pred norm | Teacher norm | Pred variance | Teacher variance | Variance ratio |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for split,methods in a['splits'].items():
        for kind,item in methods.items():
            e=item['embedding'];lines+=['| '+' | '.join(map(fmt,[split,kind]+[e[k] for k in ('mse','cosine','centered_cosine','l2_distance','norm_rmse','predicted_norm_mean','teacher_norm_mean','predicted_variance','teacher_variance','variance_ratio')]))+' |']
    lines+=['','Centered CosineはAudio Train教師平均で中心化。Mean予測の中心化ノルム0は未定義として除外し0点にしない。','',
            '## 8. Meanからの改善','', '| Space | Model | MSE reduction vs own Mean | Cosine gain vs own Mean |','|---|---|---:|---:|']
    for space in ('audio','text'):
        for kind in ('clip','imagebind'):
            e=x[space][kind]['own_mean_improvement'];lines+=['| '+' | '.join(map(fmt,[space,kind,e['mse_reduction_from_own_mean'],e['cosine_gain_from_own_mean']]))+' |']
    lines+=['','## 9. Retrieval','',
            '| Model | Positive | Gallery | R@1 | R@5 | R@10 | Random R@1 | Mean rank | Median rank | Positive cosine |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for kind,item in a['splits']['val'].items():
        r=item['retrieval']
        for definition in ('strict_pair','annotation_group'):
            s=r[definition];lines+=['| '+' | '.join(map(fmt,[kind,definition,r['gallery_size'],s['recall']['1'],s['recall']['5'],s['recall']['10'],s['random_expected_recall']['1'],s['mean_rank'],s['median_rank'],s['positive_cosine']]))+' |']
    lines+=['','GalleryはSplit内の元音声SHAで重複排除。同注釈グループ正例は補助評価で、音響的一致を仮定しない。全Train指標とRandom R@5/10はevaluation/embedding/metrics.json。','',
            '## 10. RVQ再現・多様性','',
            '| Split | Model | RVQ6 match | RVQ12 match | RVQ6 exact | RVQ12 exact | Unique6 | Unique12 | Mean entropy6 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for split,methods in rvq['splits'].items():
        for kind,r in methods.items():
            lines+=['| '+' | '.join(map(fmt,[split,kind,r['rvq6_match'],r['rvq12_match'],r['rvq6_exact'],r['rvq12_exact'],r['unique_rvq6'],r['unique_rvq12'],np.mean([v['entropy_bits'] for v in r['levels'][:6]])]))+' |']
    lines+=['','各段match/entropy/histogramはevaluation/rvq/metrics.json。Val shuffleは同画像・注釈グループを避けた全単射。','',
            '## 11. 旧Art2Musとの同一MUSE-VA Val比較','',
            '表7のold_clip/old_imagebindは旧P-A1/P-A2のBestを再学習せず適用した結果。同じ画像・教師・MUSE Train平均で評価。新モデルはMUSEと同分布で学習しているため、この差だけでArt2Musデータの優劣は判断できない。互換性は画像Encoder/preprocess/weightsとAudio assets/mono/rate/window/raw契約を検証。','',
            '## 12. Direct-Text比較','',
            x['comparison_policy']+'。Audioは3窓Raw音声教師、Textはmusic_tags文字列Raw教師→Mapper Unit。表8は各空間内Meanとの差を記述するもので、空間を跨ぐ性能順位ではない。','',
            'Text側RVQ/Mapperの保存指標、音声側との空間・正規化差とTrain4件差はcomparison/comparison.jsonに保存。既存Text音源は再生成しない。','',
            '## 13. 推論時間','', '| Model | Audio encoder ms | Audio MLP ms | Audio RVQ ms | Audio total median ms | Audio total p95 ms | Text total median ms |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for kind in ('clip','imagebind'):
        s=x['audio_latency']['models'][kind]['summary'];t=x['text_latency']['models'][kind]['warm']
        lines+=['| '+' | '.join(map(fmt,[kind,s['encoder_ms']['median'],s['projection_ms']['median'],s['rvq_ms']['median'],s['total_ms']['median'],s['total_ms']['p95'],t['image_to_rvq']['median_seconds']*1000]))+' |']
    lines+=['','batch1/warm10、画像デコード+Encoder+MLP+IPC+CPU RVQ、AudioはMapperなし。初回・各成分p95はevaluation/latency.json。Textは以前の測定で同時測定ではない。MRT2同時実行時のGPU競合は含まない。','',
            '## 14. 限界','',
            'MUSE-VAは共通テキストを基に作られた合成画像・音楽。自然画像一般化や因果的なデータ品質改善を示さない。各1seed、異なるTrain件数/更新回数、窓は先頭30秒、旧モデルは別分布で学習。Embedding/RVQ再現は音楽の画像適合性や音質を測っていない。ブラインド聴取は未評価。','',
            '## 15. Q1–Q6と次の実験','']
    for kind,old in (('clip',.10743),('imagebind',.13824)):
        v=a['splits']['val'][kind]['embedding']['variance_ratio']
        lines+=['- Q1 '+kind+': MUSE Val分散比 '+fmt(v)+'、旧Art2Mus自身のVal参考値 '+fmt(old)+
                '。参考値より'+('高い' if v>old else '低い/同等')+'。分布が異なるため改善の因果結論にはせず、Centered Cosine・Mean改善・同一Val旧モデルも併せて判断。']
    val=a['splits']['val'];cl=val['clip']['embedding'];ib=val['imagebind']['embedding']
    winners={key:('同等' if cl[key]==ib[key] else 'CLIP' if (cl[key]<ib[key] if key=='mse' else cl[key]>ib[key]) else 'ImageBind')
             for key in ('mse','cosine')}
    lines+=['- Q2: 同一Raw Audio Valの低MSE側は'+winners['mse']+'、高Cosine側は'+winners['cosine']+'。画像依存性・Retrieval/RVQ・未評価の音楽品質も分けて判断する。']
    for kind in ('clip','imagebind'):
        e=val[kind]['embedding'];old=val['old_'+kind]['embedding'];mean=val['mean_audio']['embedding'];sh=val[kind+'_shuffled']['embedding']
        r=rvq['splits']['val'][kind];rm=rvq['splits']['val']['mean_audio']
        lines+=['- Q3 '+kind+': 同一MUSE Valで新−旧 MSE='+fmt(e['mse']-old['mse'])+'、Cosine='+fmt(e['cosine']-old['cosine'])+'。旧モデルは再学習なし、新モデルは同分布のTrainで学習。',
                '- Q4 '+kind+': Mean比MSE改善='+fmt(1-e['mse']/mean['mse'])+'、正対応−shuffle Cosine='+fmt(e['cosine']-sh['cosine'])+
                '、RVQ6列種類数='+str(r['unique_rvq6'])+'（Mean='+str(rm['unique_rvq6'])+'）。これらは画像条件変化の数値で、聴覚差は未評価。',
                '- Q5 '+kind+': 各空間内Mean比MSE改善はAudio='+fmt(x['audio'][kind]['own_mean_improvement']['mse_reduction_from_own_mean'])+
                '、Text='+fmt(x['text'][kind]['own_mean_improvement']['mse_reduction_from_own_mean'])+'。異なる教師分布のためこの差を方式の優劣に変換しない。']
    supported=all(val[k]['embedding']['mse']<val['mean_audio']['embedding']['mse'] and
                  val[k]['embedding']['cosine']>val[k+'_shuffled']['embedding']['cosine'] for k in ('clip','imagebind'))
    lines+=['- Q6: '+('両AudioモデルがMeanとshuffleを改善しており、Audio改善を追う数値的な動機はある。' if supported else
                        '両Audioモデルで一貫したMean/shuffle改善を確認できず、追加のAudio大規模学習より原因診断を先に行う。')+
            '方式の最終優先順位は固定10画像の別コマンド生成・共通gainでの比較聴取後に決める。複数seed/同一更新回数/自然画像も次の検証候補。', '']
    with Path(path).open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
