"""Build the AGENTS10 report and local source-media gallery from completed outputs."""
import argparse
import csv
import html
import json
from pathlib import Path
import shutil
import sys

import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.art2mus_postval import TRAIN, digest, read, save, table


def csv_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def markdown_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(v) for v in row)+' |' for row in rows])


def gallery(root):
    out=root/'representatives'
    out.mkdir(exist_ok=False)
    assets=out/'assets';assets.mkdir()
    sections=[];copies={};all_rows=[]
    labels={'similar_windows':'窓Embeddingが近い','dissimilar_windows':'窓Embeddingが離れる',
            'largest_token_change':'平均化によるToken変化が大きい',
            'smallest_token_change':'平均化によるToken変化が小さい'}
    for split in ('train','val'):
        for row in read(root/'rvq'/split/'representatives.json'):
            assert row['split']==split and split!='test'
            audio=Path(row['audio_path'])
            dest=assets/(row['audio_key']+audio.suffix)
            if not dest.exists():
                shutil.copyfile(audio,dest)
                if digest(dest)!=row['source_sha256']:
                    raise ValueError('Copied source audio checksum mismatch')
                copies[str(dest.relative_to(out))]={'source':str(audio),'sha256':digest(dest)}
            image_paths=[]
            for name in row['image_paths']:
                source=Path(name)
                target=assets/(digest(source)+source.suffix)
                if not target.exists():
                    shutil.copyfile(source,target)
                    copies[str(target.relative_to(out))]={'source':str(source),'sha256':digest(target)}
                image_paths.append(str(target.relative_to(out)))
            h=html.escape
            cards=''.join(f'<img src="{h(name)}" loading="lazy">' for name in image_paths)
            token_rows=[]
            for i in range(4):
                label='Zmean' if i==3 else f'Z{i+1}'
                token=row['mean_tokens'] if i==3 else row[f'z{i+1}_tokens']
                token_rows.append(f'<tr><td>{label}</td><td>{h(str(token[:6]))}</td><td>{h(str(token[6:]))}</td></tr>')
            metrics={k:row[k] for k in ('cosine_12','cosine_23','cosine_13','window_mean_cosine',
                'mean_norm','norm_shrink_fraction','padding_seconds_total','window_mean_match_6')}
            sections.append(f'''<article><h2>{h(split)} / {h(labels[row['category']])} #{row['rank']}</h2>
<p>{h(row['audio_id'])} / {h(', '.join(row['image_ids']))}</p><div>{cards}</div>
<audio controls preload="none" src="{h(str(dest.relative_to(out)))}"></audio>
<p>音源クリップ内の0–10秒 / 10–20秒 / 20–30秒がZ1 / Z2 / Z3です。原曲のイントロを意味しません。</p>
<pre>{h(json.dumps(metrics,indent=2))}</pre>
<table><tr><th>条件</th><th>先頭6段</th><th>後半6段</th></tr>{''.join(token_rows)}</table>
<details><summary>元ファイル・ID・全指標</summary><pre>{h(json.dumps(row,ensure_ascii=False,indent=2))}</pre></details></article>''')
            all_rows.append({'split':split,'category':row['category'],'rank':row['rank'],
                             'audio_id':row['audio_id'],'audio_path':row['audio_path'],
                             'image_ids':row['image_ids'],'image_paths':row['image_paths']})
    page='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>Art2Mus 窓Embedding 代表例</title>
<style>body{font:16px sans-serif;max-width:1100px;margin:30px auto;background:#f6f7f9;color:#20252c}
article{padding:24px;background:white;margin:20px 0;border:1px solid #ddd;border-radius:8px}
img{max-width:300px;max-height:260px;margin:8px}audio{width:100%}pre{overflow:auto;background:#f5f5f5;padding:12px}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px;text-align:left}</style>
<h1>Art2Mus: 10秒窓と平均教師の代表例</h1>
<p>Train・Validationを別に、4分類×3件を抽出。極端例の確認用であり、無作為標本や音楽品質の評価ではありません。
元の画像と音声を複製しているため、追加MRT2生成は含みません。</p>'''+''.join(sections)+'</html>'
    with (out/'index.html').open('x') as f:
        f.write(page)
    save(out/'media_manifest.json',copies)
    table(out/'sources.csv',all_rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('outputs/projection/art2mus_diagnostics_01'))
    parser.add_argument('--document',type=Path,default=Path('docs/art2mus_diagnostics_20261110.md'))
    args=parser.parse_args()
    root=args.root.resolve()
    document=args.document.resolve()
    if read(root/'execution.json')['status']!='complete':
        raise ValueError('Experiment phases incomplete')
    gallery(root)
    a={p.parent.name:read(p) for p in sorted((root/'overfit').glob('*/metrics.json'))}
    aq=read(root/'rvq/overfit_metrics.json')
    ws={s:read(root/'windows'/s/'summary.json') for s in ('train','val')}
    wq={s:read(root/'rvq'/s/'metrics.json') for s in ws}
    features={s:csv_rows(root/'windows'/s/'feature_stats.csv') for s in ws}
    distributions={s:csv_rows(root/'rvq'/s/'distributions.csv') for s in ws}
    def feature(split,condition):
        return next(r for r in features[split] if r['stratum']=='three_windows' and r['condition']==condition)
    def distribution(split,condition):
        return [r for r in distributions[split] if r['group']=='three_windows/'+condition]
    def stat(split,key,stratum='three_windows'):
        return ws[split][stratum]['statistics'][key]
    a_rows=[]
    for name,m in a.items():
        a_rows.append([name,f"{m['cosine']:.9f}",f"{m['mse']:.8g}",f"{m['predicted_norm']:.5f}",
            f"{m['variance_ratio']*100:.3f}%",f"{m['l2']['mean']:.5f}",
            f"{m['retrieval']['recall_at_1']*100:.2f}% / {m['retrieval']['recall_at_5']*100:.2f}%",
            f"{aq[name]['match_rate_first_6']*100:.3f}%"])
    b_rows=[]
    for s in ws:
        b_rows.append([s,ws[s]['all']['audio_targets'],ws[s]['all']['pairs'],
            ws[s]['three_windows']['audio_targets'],ws[s]['at_most_two_windows']['audio_targets'],
            ws[s]['padded']['audio_targets'],ws[s]['tail_padding_ge_0_5s']['audio_targets']])
    b_stats=[]
    for label,key,scale in [('窓間Cosine（3組の平均）','pairwise_cosine_mean',1),
                            ('窓とZmeanのCosine（3窓の平均）','window_mean_cosine',1),
                            ('窓ノルム（3窓の平均）','window_norm_mean',1),
                            ('Zmeanノルム','mean_norm',1),('ノルム縮小率（%）','norm_shrink_fraction',100)]:
        for s in ws:
            m=stat(s,key)
            b_stats.append([label,s,*[f'{m[k]*scale:.5f}' for k in ('mean','median','std_ddof_0','p05','p95')]])
    comparisons=[]
    for i,j,label in [(0,1,'Z1–Z2'),(1,2,'Z2–Z3'),(0,2,'Z1–Z3'),(0,3,'Z1–Zmean'),(1,3,'Z2–Zmean'),(2,3,'Z3–Zmean')]:
        for s in ws:
            m=wq[s]['three_windows'][f'{i+1}-{j+1}']
            comparisons.append([label,s,f"{m['match_rate_first_6']*100:.2f}%",f"{m['match_rate_12']*100:.2f}%",
                                f"{m['whole_sequence_first_6']*100:.2f}%"])
    entropy_rows=[];summary={}
    for s in ws:
        summary[s]={}
        for c in ('z1','z2','z3','mean'):
            d=distribution(s,c);f=feature(s,c)
            ent=float(np.mean([float(r['entropy_bits']) for r in d[:6]]))
            summary[s][c]={'entropy_first6_mean':ent,
                'variance_mean':float(f['dimension_variance_mean']),
                'norm_mean':float(f['norm_mean']),
                'level1_unique_tokens':int(d[0]['unique_tokens']),
                'unique_sequences_first6':int(d[0]['unique_sequences_first_6'])}
            entropy_rows.append([s,c,f"{float(f['dimension_variance_mean']):.6f}",
                f'{ent:.5f}',d[0]['unique_tokens'],f"{float(d[0]['top_token_fraction'])*100:.2f}%",
                d[0]['unique_sequences_first_6'],d[0]['unique_sequences_12']])
        summary[s]['variance_retained_vs_average_window']=summary[s]['mean']['variance_mean']/np.mean(
            [summary[s][c]['variance_mean'] for c in ('z1','z2','z3')])
    representatives=[]
    for s in ws:
        for r in read(root/'rvq'/s/'representatives.json'):
            representatives.append([s,r['category'],r['audio_id'].split(':')[-1],
                ', '.join(r['image_ids']),f"{r['pairwise_cosine_mean']:.4f}",
                f"{r['window_mean_match_6']*100:.2f}%",f"{r['padding_seconds_total']:.4f}s"])
    main_logs={}
    for name in ('P-A1','P-A2'):
        row=csv_rows(TRAIN/name/'history.csv')[-1]
        main_logs[name]={k:float(row[k]) for k in ('epoch','train_cosine_similarity','val_cosine_similarity','train_mse','val_mse')}
    save(root/'summary.json',{'overfit':a,'overfit_rvq':aq,'window_conditions':summary,
         'window_statistics':ws,'window_rvq':wq,'existing_main_last_epoch_log':main_logs})
    prefix='../'+str(root.relative_to(REPO))
    table_a=markdown_table(['条件（500 epoch）','Cosine ↑','MSE ↓','予測ノルム','分散/教師','L2 ↓','R@1 / R@5','RVQ先頭6一致'],a_rows)
    table_b=markdown_table(['Split','unique Audio','ペア','3窓','2窓','paddingあり','padding ≥0.5秒'],b_rows)
    table_stats=markdown_table(['指標','Split','平均','中央値','標準偏差','p05','p95'],b_stats)
    table_tokens=markdown_table(['比較','Split','先頭6段の位置一致','全12段の位置一致','先頭6段すべて一致'],comparisons)
    table_entropy=markdown_table(['Split','条件','次元別分散平均','先頭6段平均Entropy (bit)','第1段種類数','第1段最大占有率','6段列種類数','12段列種類数'],entropy_rows)
    table_reps=markdown_table(['Split','分類','Audio ID末尾','画像ID','窓間Cosine','窓–平均の6段一致','padding合計'],representatives)
    source=read(root/'provenance.json')
    integrity=read(root/'input_integrity_after.json')
    execution=read(root/'execution.json')
    text=f'''# Art2Mus: 64ペアOverfitと10秒窓平均の診断（AGENTS10）

## 結果と判断

**現行2層MLPは64ペアをほぼ完全に記憶できました。3窓平均は教師の分散を少し縮小しますが、
教師をほぼ一定にするほどの集中は観測されませんでした。**
現時点でモデル容量の拡大や教師平均の廃止を第一選択にする証拠は弱く、
まず最適化条件を統制し、その後に方向・対応の学習を改善するLossの比較を推奨します。

ユーザーの前回試聴所見（Projection条件の音楽が似る、教師条件では差を感じる）を問題設定としました。
今回こちらで新しい聴感評価は行っていません。以下はEmbedding・Tokenの診断です。

## 条件と入力の保護

- 新規出力：`{root.relative_to(REPO)}`。本学習結果からのFine-tuningはありません。
- 固定Train 7,997 / Validation 1,000の既存キャッシュを使用。**Testの特徴・音声は未使用**です。
  manifestに含まれる全Splitのラベルを整合性検査することと、Test特徴の読込は区別しています。
- 画像Encoder・MusicCoCa Audio Encoderは再推論せず、キャッシュのチェックサムを照合して再利用しました。
  RVQは元と同じ凍結重みでRawベクトルを量子化しています。Text Encoder / Mapperは通していません。
- W&B無効、CPU・4 threads。MRT2、既存Web UI・VLM・本学習・CSV・キャッシュは変更していません。
- 元入力{integrity['files']:,}ファイルのサイズ・更新時刻を照合し、うち{integrity['content_hash_checked']}件はSHA-256も照合、変更0件。
  全キャッシュを内容再ハッシュしたという意味ではありません。Testキャッシュはstatのみです。

## 実験A：固定64ペアの意図的な記憶

TrainのPair IDを辞書順に並べ、NumPy `default_rng(42)`で順序を固定しました。
画像コンテンツSHAとAudio targetが重複しないよう選び、各窓の実音声が9.9秒以上ある3窓ペアを64件採用しました。
CLIP・ImageBindは同じPair ID順で画像特徴と教師を参照します。
[固定IDと元パス]({prefix}/selected_pairs.csv)、[選定条件]({prefix}/selection.json)を保存しました。

モデルは既存`ProjectionMLP`を新規初期化（CLIP入力512 / ImageBind入力1024、Hidden1024、GELU、出力768）。
Dropout=0、weight decay=0、AdamW、MSE + 0.1×Cosine Loss、Norm Loss=0、Raw教師、出力正規化なし、
batch64、seed42、500 epochです。1 epochは64ペア全体の1 optimizer stepです。
各epoch終了後、同じ64ペアをeval modeで評価しました。Validationによる選択・早期停止はありません。

1e-4では500 epoch時点でもLossが低下中で、Cosineは0.95に未到達でした。
これは「停滞した」「容量がない」という結果ではありません。
有限の500 stepでの収束速度を確認するため、同じ構造・Loss・初期Seedの新規モデルで1e-3を1条件だけ比較しました。
両条件を全500 epoch実行し、16ペア補助実験や構造・Lossの変更は行っていません。

{table_a}

教師ノルム平均は26.445780、次元別分散平均は0.702108です（64件、ddof=0）。
1e-3でCosine平均が0.95へ初めて到達したのはCLIP {a['clip_lr0.001']['first_epoch_mean_cosine_ge_095']} epoch、
ImageBind {a['imagebind_lr0.001']['first_epoch_mean_cosine_ge_095']} epoch、0.99へはそれぞれ
{a['clip_lr0.001']['first_epoch_mean_cosine_ge_099']} / {a['imagebind_lr0.001']['first_epoch_mean_cosine_ge_099']} epochでした。
最終の各ペアCosine最小値も{a['clip_lr0.001']['cosine_distribution']['min']:.7f} / {a['imagebind_lr0.001']['cosine_distribution']['min']:.7f}で、平均値だけが高い状態ではありません。

先頭6段が列全体として一致したのはCLIP 64/64、ImageBind 63/64。
全12段の位置一致率はそれぞれ{aq['clip_lr0.001']['match_rate_12']*100:.4f}% / {aq['imagebind_lr0.001']['match_rate_12']*100:.4f}%、
12段すべて一致は62/64 / 61/64です。先頭6段の分布はCLIPで教師と完全一致し、
ImageBindも1位置の差に限られました。段別Histogram・Entropy・種類数は
[AのToken分布]({prefix}/rvq/overfit_distributions.csv)にあります。
Token一致率は音楽の良さや人の感じるスタイル一致率ではありません。

![Loss・MSE・Cosine・分散の推移]({prefix}/plots/overfit_curves.png)

Epoch 1/10/100/500で各パラメータの勾配が有限か検査し、初期から最終Epochへのパラメータ差も記録しました。
Pair ID対応・キャッシュSHAを確認し、Lossには既存`loss_terms`を使用しました。
勾配・パラメータ差・最終Checkpoint・768次元別統計は各`overfit/*/`へ保存しています。
1e-3でLoss/MSE・ノルム・分散・RVQまで再現できたため、この64件では致命的な対応ミス・Loss不具合・容量不足を支持しません。

ImageBindは今回の両LR条件で早く記憶できましたが、入力次元とMLPパラメータ数が異なり、
Art2Musの対応選定はImageBindに依存しています。単一64件・単一Seedなので一般的優位性は判定できません。
64件の記憶は7,997件の再現能力、未知画像への汎化、画像から音楽が一意に決まることを保証しません。

## 実験B：ユニークAudio target単位の窓分析

同じAudio targetを参照する複数ペアは1回だけ計測しました。Embedding値が同じでも、元音声・区間が異なるtargetは統合しません。
窓は**FMAクリップ内**の0–10 / 10–20 / 20–30秒で、原曲のイントロ30秒ではありません。
Zmeanは利用できるRaw窓Embeddingの算術平均で、保存済みmeanとの配列完全一致を全対象で確認しました。

{table_b}

1窓以下は0件でした。窓が欠ける例はZ3を除外し、ゼロベクトルを解析・RVQへ混ぜていません。
音声をモノラル平均・16kHzへリサンプルし、Hop10秒で末尾まで切り出す既存実装では、
10秒未満の末尾をゼロ埋めします。末尾窓も平均で同じ重みです。
ここでpadding量はキャッシュの実音声区間から推定し、1/16000秒以下の差は無視しました。
MP3の29.98秒程度の長さもpaddingありに数えるため、paddingあり＝大きな欠損ではありません。

### 窓同士と平均教師の幾何

以下は3窓が揃う同一Audio集合での比較です。窓間Cosineは各targetの3組を平均し、窓–平均も3窓を平均してからtarget間で集計しています。
標準偏差はddof=0、Percentileはtarget単位です。

{table_stats}

異なる楽曲との比較には、同一3窓集合内でseed42の順列を作り、各targetを循環して隣の別targetに対応させました。
全組合せの推定ではなく、Train {ws['train']['three_windows']['audio_targets']:,}組 / Validation {ws['val']['three_windows']['audio_targets']:,}組の固定標本です。
異なる楽曲のZ1同士のCosine平均はTrain {ws['train']['three_windows']['between_track_z1_cosine']['mean']:.5f}、
Validation {ws['val']['three_windows']['between_track_z1_cosine']['mean']:.5f}で、窓内の約0.84–0.85よりかなり低くなりました。
共通方向はありますが、同じ曲内の安定性はそれだけでは説明できません。
Zmean同士の曲間Cosineは{ws['train']['three_windows']['between_track_mean_cosine']['mean']:.5f} /
{ws['val']['three_windows']['between_track_mean_cosine']['mean']:.5f}へ少し上昇しています。

![Trainの窓Cosine・ノルム分布]({prefix}/plots/train_window_distributions.png)
![Validationの窓Cosine・ノルム分布]({prefix}/plots/val_window_distributions.png)

窓内ばらつき `mean_i ||Zi − Zmean||²` とノルム縮小のPearson相関は
Train {ws['train']['three_windows']['pearson_within_msd_vs_norm_shrink']:.5f} /
Validation {ws['val']['three_windows']['pearson_within_msd_vs_norm_shrink']:.5f}でした。
窓ノルムがほぼ一定（約27.9）で方向が変わるため、平均の相殺が縮小を生むという幾何と整合します。
`mean_i ||Zi||² − ||Zmean||² = mean_i ||Zi − Zmean||²` も数値誤差内で確認しました。
この相関を音楽的な個性の因果効果と解釈していません。

3窓平均のtarget間の次元別分散は、3つの単窓それぞれのtarget間分散の平均に対して
Train **{summary['train']['variance_retained_vs_average_window']*100:.2f}%** / Validation
**{summary['val']['variance_retained_vs_average_window']*100:.2f}%**が残りました。
低下は約12–13%で、現行Projectionの「教師分散の約11–14%しか出力しない」縮小とは規模が異なります。
分母が異なる2つの比率なので、単純に引き算して原因の寄与率とはしません。

### 窓数・パディング別の注意

2窓群はTrain 89 target / Validation 12 target。平均paddingは
{stat('train','padding_seconds_total','at_most_two_windows')['mean']:.3f}秒 /
{stat('val','padding_seconds_total','at_most_two_windows')['mean']:.3f}秒、ノルム縮小率は
{stat('train','norm_shrink_fraction','at_most_two_windows')['mean']*100:.2f}% /
{stat('val','norm_shrink_fraction','at_most_two_windows')['mean']*100:.2f}%と大きめでした。
実音声が短い末尾を同じ重みで扱う例は個別確認を優先すべきです。

3窓かつpadding <0.05秒に限定しても、窓間Cosineは
{stat('train','pairwise_cosine_mean','three_windows_small_padding')['mean']:.5f} /
{stat('val','pairwise_cosine_mean','three_windows_small_padding')['mean']:.5f}、ノルム縮小は
{stat('train','norm_shrink_fraction','three_windows_small_padding')['mean']*100:.2f}% /
{stat('val','norm_shrink_fraction','three_windows_small_padding')['mean']*100:.2f}%で、大勢は変わりません。
paddingあり/なし・0.5秒以上の群も[全統計JSON]({prefix}/windows/train/summary.json)で分離しました。
群の内容が異なる観察比較なので、paddingだけの効果とは断定しません。

### 同じRVQに入れたTokenの変化

{table_tokens}

先頭6段では窓–平均の位置一致が約62–68%、つまり平均化で約32–38%の位置が変わります。
3窓平均の幾何的な変化は比較的小さくても、RVQの離散境界には影響します。
全段の段別一致率と各targetの12 Tokenは`rvq/train`・`rvq/val`へ保存しました。
これだけから、変わったTokenが楽曲スタイルの劣化や改善を表すとは判断できません。

{table_entropy}

比較は3窓が揃う同じ対象数に揃えています。Entropyは各段の経験分布のShannon Entropyを計算し、先頭6段で平均しました。
平均化で種類数・Entropyは少し減っていますが、Trainの第1段ではZ1/Z2/Z3が562/572/574種類に対しZmeanは538種類、
先頭6段列も7,137/7,174/7,170に対し7,090種類で、多様な列が残っています。
Validationでも第1段250種類・6段列971種類が残り、前回Projectionの第1段33/40種類への集中よりずっと広い状態です。
TrainとValidationの種類数は標本数が違うため直接大小を比較しません。
教師平均に軽度の集中はあるものの、教師自体がほぼ一様にCollapseするという仮説は支持されません。

![Train: 段ごとのEntropyとToken種類数]({prefix}/plots/train_rvq_distributions.png)
![Validation: 段ごとのEntropyとToken種類数]({prefix}/plots/val_rvq_distributions.png)
![Train: 窓内分散・ノルム縮小・Token変化の関係]({prefix}/plots/train_associations.png)

### 代表例と人手での確認

3窓集合から各分類上位3件、Train/Validationを別々に抽出しました。同じ音声が複数分類に現れる場合があります。
「似る/離れる」は3組の窓Cosine平均、「Token変化」は3窓とZmeanの先頭6段の位置一致率平均で順位付けしています。
これは極端例の抽出で、無作為な聴感評価セットではありません。

{table_reps}

[画像・元音声・窓別指標・Tokenを並べた確認ページ]({prefix}/representatives/index.html)を用意しました。
元の画像・音声の複製だけを置き、MRT2での追加生成はしていません。
元ファイルパス・Audio ID・画像IDは`rvq/*/representatives.csv/json`、
複製元とSHAは`representatives/media_manifest.json`で確認できます。
今後の生成確認では、似た窓/異なる窓の両極端の少数例で同じMRT2乱数条件を固定し、
Z1/Z2/Z3/Zmeanを聴き比べると、Token変更が聴感へつながるかを直接調べられます。

## Q1–Q4への回答と次の優先順位

**Q1：現在のMLPに少数ペアの再現能力はあるか。**
あります。LR1e-3では既存2層1024 MLPで両Encoderとも64件のRaw教師をほぼ再現し、
分散とRVQも回復しました。LR1e-4の500 step未達だけを容量不足と判断するのは不適切です。
ただし全件の容量や汎化は未判定です。

**Q2：3窓平均が個別性を大きく失わせているか。**
平均的には方向・ノルム・target間分散とToken多様性がかなり保たれ、
全体のProjection Collapseを教師平均だけで説明する証拠は弱い結果でした。
一方、窓差の大きい曲・短いpadding窓では変化が大きく、RVQ位置も3分の1程度変わります。
音楽的代表性は幾何だけでは保証できないため、単窓対照と少数の人手確認には意味があります。

**Q3：現行Projectionの分散縮小を何が説明できそうか。**
画像から音楽対応を十分に予測できないときのMSE回帰の平均化、最適化・正則化、
画像と音楽の対応の曖昧さ、画像特徴が保持する音楽情報の限界が候補です。
64件では同じLossで分散を回復できたので「このLossなら必ず定数になる」とも言えません。
1e-3で記憶速度が変わることは最適化感度の証拠ですが、元の全件条件のLRが不適切とまでは証明しません。
元の本学習最終ログのTrain CosineはCLIP {main_logs['P-A1']['train_cosine_similarity']:.4f} / ImageBind {main_logs['P-A2']['train_cosine_similarity']:.4f}、
Valは{main_logs['P-A1']['val_cosine_similarity']:.4f} / {main_logs['P-A2']['val_cosine_similarity']:.4f}でした。
Trainログはdropoutあり・更新途中のバッチ平均なので、eval modeで同じCheckpointを評価した値とは区別します。
既存Valだけから汎化ギャップかTrain fit不足かを決めず、全件Trainのeval mode診断が次の切り分けに役立ちます。

**Q4：次のAblationの順序。今回は下記を実行していません。**

| 順位 | 比較・確認 | 今回の証拠 | 残る不確実性・統制 |
| --- | --- | --- | --- |
| 1 | 既存BestのTrainをeval modeで確認し、Raw教師・現Loss固定で小規模LR比較（例1e-4/3e-4/1e-3） | 64件ではLRで収束が大きく変化 | 64件の最適LRは全件の最適LRと限らない。Dropout/weight decayは一旦本学習値で固定。Train/Val両方を測り、更新回数も記録 |
| 2 | MSE=1固定、Cosine重み .1/.5/1などの少数比較 | ノルム補正だけでは改善しなかった。方向・対応の学習不足が残る | 重み変更で分散・MSE・RVQがどう交換されるか未検証。1で選んだ最適化条件と評価指標を共通にする |
| 3 | 同一の3窓完全例で固定単窓（例Z2）vs 3窓平均教師 | 全体の崩壊は小さいがToken位置の32–38%が変化 | 単窓で音楽個性や汎化が良くなる保証はない。両条件の画像集合・Split・loss・LRを揃える。原曲イントロ比較としない |
| 4 | 少量のContrastive項を追加した対応識別の比較 | 全件Retrievalが低く、平均的出力に寄る問題が残る | 64件で現Lossも記憶できるため必須とは未証明。複数正例・共有target・意味的に妥当な非対応曲を単純な負例扱いしない |
| 5 | Hidden/層数の比較 | 現構造は64件を再現できる | 全件で不足する可能性は残る。先に最適化と目的関数の比較を済ませ、パラメータ数増加だけで結論しない |

ノルムや分散を教師へ近づけることだけを採用基準にせず、共通のCosine・MSE・Retrieval・
RVQ先頭6段・Token分布と固定条件の生成音の確認を併用する方針です。Testは最終条件確定まで保持します。

## 再現・成果物

既存の`projection/*`は変更せず、独立スクリプトを追加しました。

- `scripts/art2mus_diagnostics.py`：選定・Overfit・窓解析・RVQ・グラフ・入力監査。
- `scripts/run_art2mus_diagnostics.py`：環境分離、条件付きLR確認、工程ログ。既存出力への再実行を拒否。
- `scripts/art2mus_diagnostics_report.py`：結果の集計・本レポート・元音声/画像の確認ページ。
- `tests/test_art2mus_diagnostics.py`：Train限定・重複排除・欠けた窓の除外・平均の分散恒等式・Token指標の5テスト。

新しい実験名での再現例（`magenta-realtime`内、下記のsuffixは未使用名に変更）：

```bash
../.venv-projection/bin/python -B scripts/run_art2mus_diagnostics.py \\
  --root outputs/projection/art2mus_diagnostics_replay_01
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 ../.venv-projection/bin/python -B \\
  scripts/art2mus_diagnostics_report.py \\
  --root outputs/projection/art2mus_diagnostics_replay_01 \\
  --document docs/art2mus_diagnostics_replay_01.md
```

学習は`.venv-projection`、RVQは既存`.venv`、描画は独立`.venv-diagnostics-plot`を使用しました。
既存2環境の依存は変更していません。描画環境の固定依存は`reports/plot_requirements.txt`へ保存しています。
Overfitの学習ループは約3–4秒/条件、窓解析工程{next(s['seconds'] for s in execution['stages'] if s['name']=='windows'):.2f}秒、
RVQ工程{next(s['seconds'] for s in execution['stages'] if s['name']=='rvq'):.2f}秒でした。
工程の起動・読込込み時間は`stages/*.json`へ分けて記録しており、実モデルの推論性能比較ではありません。

固定CSV SHA-256：`{source['csv_sha256']}`。
使用した音声前処理・Audio Encoder・RVQのSHA、画像モデル契約、キャッシュfingerprint、元コードSHAは
[provenance.json]({prefix}/provenance.json)へ保存しました。
RVQ SHA-256：`{read(root/'rvq/provenance.json')['quantizer_sha256']}`。

主な保存物：

- `overfit/*/`：設定、初期epochを含む501点の履歴、Checkpoint、勾配確認、サンプル・次元別指標、予測配列。
- `windows/train`・`windows/val`：unique Audioごとの窓指標、統計JSON、元パス、異曲固定標本、Raw窓/平均配列。
- `rvq/`：Aの一致率・分布、Bの条件別12段Token・段別一致・Histogram/Entropy・代表例。
- `plots/`：Loss曲線、窓分布、RVQ分布、関係図のPNG/SVG。
- `representatives/`：元音声/画像確認HTML、パス一覧、コピー元SHA。
- `stages/`・`execution.json`：正確なコマンド、環境、stdout/stderr、終了コード、時間。
- `inputs_before.json`・`input_integrity_after.json`：元入力の保護記録。
- `summary.json`：レポートの数値集計。

最終Checkpointは診断専用形式`kind=diagnostic_overfit`です。本学習のBestと混同しないよう、通常の推論・再開用Checkpointを置き換えません。
500 epochの継続に必要なモデル・optimizer・RNG・shuffle generator状態を保存しています。
'''
    reports=root/'reports';reports.mkdir(exist_ok=False)
    with document.open('x') as f:
        f.write(text)
    with (reports/'report.md').open('x') as f:
        f.write(text.replace(prefix,'..'))
    requirements='''contourpy==1.4.0
cycler==0.12.1
fonttools==4.68.0
kiwisolver==1.5.1
matplotlib==3.10.7
numpy==2.3.5
packaging==26.3
pillow==13.0.0
pyparsing==3.3.3
python-dateutil==4.0.0
tzdata==2026.6
'''
    with (reports/'plot_requirements.txt').open('x') as f:
        f.write(requirements)
    save(reports/'sources.json',{str(p.relative_to(REPO)):digest(p) for p in [
        REPO/'scripts/art2mus_diagnostics.py',REPO/'scripts/run_art2mus_diagnostics.py',
        Path(__file__),REPO/'tests/test_art2mus_diagnostics.py']})
    print('Report:',document)
    print('Gallery:',root/'representatives/index.html')


if __name__=='__main__':
    main()
