"""Produce AGENTS11 comparison tables and report from a completed frozen evaluation."""
import argparse
import importlib.metadata
from pathlib import Path
import sys

import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.art2mus_postval import digest, read, save, table
from scripts.art2mus_train_eval import MODELS, SPLITS, samples


def md_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(v) for v in r)+' |' for r in rows])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('outputs/projection/art2mus_train_eval_01'))
    parser.add_argument('--document',type=Path,default=Path('docs/art2mus_train_eval_20261110.md'))
    args=parser.parse_args();root=args.root.resolve();doc=args.document.resolve()
    assert read(root/'execution.json')['status']=='complete'
    s=read(root/'analysis/summary.json')
    common=read(root/'analysis/common_retrieval.json')
    full=samples(root/'analysis/full_token_statistics.csv')
    balanced=samples(root/'analysis/balanced_token_statistics.csv')
    policy=read(root/'analysis/analysis_policy.json')
    provenance=read(root/'provenance.json')
    reproduction=read(root/'analysis/validation_reproduction.json')
    integrity=read(root/'input_integrity_after.json')
    columns=[(m,split) for m in MODELS for split in SPLITS]
    summary_rows=[]
    for label,function in [
        ('Total Loss ↓',lambda v:v['projection']['total_loss']),('MSE ↓',lambda v:v['projection']['mse']),
        ('Cosine ↑',lambda v:v['projection']['cosine']),('Baseline Cosine',lambda v:v['baseline']['cosine']),
        ('Cosine − Baseline',lambda v:v['projection']['cosine']-v['baseline']['cosine']),
        ('Baseline Total Loss',lambda v:v['baseline']['total_loss']),
        ('L2平均 ↓',lambda v:v['projection']['l2']['mean']),('Norm RMSE ↓',lambda v:v['projection']['norm_rmse']),
        ('予測ノルム平均',lambda v:v['projection']['predicted_norm']['mean']),
        ('教師ノルム平均',lambda v:v['projection']['teacher_norm']['mean']),
        ('予測 次元別分散平均',lambda v:v['projection']['predicted_variance_mean']),
        ('教師 次元別分散平均',lambda v:v['projection']['teacher_variance_mean']),
        ('予測分散 / 教師分散',lambda v:v['projection']['variance_ratio']),
        ('中心化Cosine ↑',lambda v:v['projection']['centered_cosine']['distribution']['mean']),
        ('予測→Train平均 L2平均',lambda v:v['projection']['distance_to_train_mean']['mean']),
        ('予測平均→Train平均 L2',lambda v:v['projection']['mean_vector_distance_to_train_mean']),
        ('RVQ先頭6段の位置一致',lambda v:v['rvq']['predicted']['match_rate_first_6']),
        ('RVQ全12段の位置一致',lambda v:v['rvq']['predicted']['match_rate_12'])]:
        summary_rows.append([label,*[f'{function(s[m][split]):.6f}' for m,split in columns]])
    for group in ('predicted','teacher'):
        values=[]
        for m,split in columns:
            use=[r for r in full if r['model']==m and r['split']==split and r['group']==group and int(r['level'])<=6]
            values.append(f"{np.mean([float(r['entropy_bits']) for r in use]):.6f}")
        summary_rows.append([group+' 先頭6段平均Entropy (bit)',*values])
    comparison=md_table(['指標','CLIP Train','CLIP Val','ImageBind Train','ImageBind Val'],summary_rows)
    own_rows=[];common_rows=[];norm_rows=[];diversity_rows=[];balanced_rows=[]
    for m,split in columns:
        for group in ('projection','baseline'):
            own=s[m][split]['retrieval' if group=='projection' else 'baseline_retrieval']
            own_rows.append([m,split,group,own['unique_images'],own['gallery_size'],
                f"{own['recall_at_1']*100:.4f}%",f"{own['recall_at_5']*100:.4f}%"])
            r=common[m][split][group]
            common_rows.append([m,split,group,f"{r['recall_at_1']*100:.4f}% ({r['hits_at_1']}/{r['defined_queries']})",
                                 f"{r['recall_at_5']*100:.4f}% ({r['hits_at_5']}/{r['defined_queries']})"])
            n=s[m][split][group]['predicted_norm']
            norm_rows.append([m,split,group,*[f'{n[k]:.5f}' for k in ('mean','std_ddof_0','min','p05','median','p95','max')]])
        for group in ('predicted','teacher','baseline'):
            d=[r for r in full if r['model']==m and r['split']==split and r['group']==group]
            entropy=np.mean([float(r['entropy_bits']) for r in d if int(r['level'])<=6])
            first=next(r for r in d if r['level']=='1')
            diversity_rows.append([m,split,group,first['count'],f'{entropy:.5f}',first['unique_tokens'],
                                   first['unique_sequences_first_6'],first['unique_sequences_12']])
            d=[r for r in balanced if r['model']==m and r['split']==split and r['group']==group]
            entropies=[];uniques=[]
            for repeat in sorted({int(r['repeat']) for r in d}):
                rows=[r for r in d if int(r['repeat'])==repeat]
                entropies.append(np.mean([float(r['entropy_bits']) for r in rows if int(r['level'])<=6]))
                uniques.append(int(next(r for r in rows if r['level']=='1')['unique_tokens']))
            balanced_rows.append([m,split,group,len(entropies),f'{np.mean(entropies):.5f}',
                f'{np.percentile(entropies,5):.5f}–{np.percentile(entropies,95):.5f}',f'{np.mean(uniques):.2f}'])
    logs=samples(root/'analysis/training_log_comparison.csv')
    log_table=md_table(['モデル','ログEpoch','学習中Train Loss','固定Best eval Train Loss','学習中Train Cosine','固定Best eval Train Cosine'],[
        [r['model'],r['epoch'],f"{float(r['logged_train_loss']):.7f}",f"{float(r['fixed_best_eval_train_loss']):.7f}",
         f"{float(r['logged_train_cosine']):.7f}",f"{float(r['fixed_best_eval_train_cosine']):.7f}"] for r in logs])
    for m in MODELS:
        assert reproduction[m]['metrics_equal'] and reproduction[m]['rvq_metrics_equal']
        assert all(v==0 for v in reproduction[m]['max_abs_array_difference'].values())
    prefix='../'+str(root.relative_to(REPO))
    text=f'''# Art2Mus Bestモデルの全Train評価とValidation比較（AGENTS11）

## 結論

**Trainにも大きな分散縮小とToken集中があり、Trainだけを高精度で再現してValで崩れる状態ではありません。**
両モデルはTrain・ValともMean Teacher Baselineを上回りますが、個々の教師の再現は限定的です。
観測は仮説C（両Splitで改善と分散縮小が共存）に最も直接対応し、仮説Aの「全件Trainへの適合不足」も支持します。
この適合不足が最適化・正則化・目的関数・入力情報・ペアの曖昧さのどれで生じるかは、今回だけでは分離できません。
次は現Loss・Raw教師を固定したLR 1e-4 / 3e-4 / 1e-3比較を推奨します。

今回実施したのは保存済みBestの推論・集計だけです。**追加学習・Fine-tuning・新規音楽生成・Test評価は実施していません。**

## モデル・評価方法

| 項目 | 条件 |
| --- | --- |
| P-A1 | CLIP ViT-B/32、Best Epoch47、Hidden1024・GELU・Dropout設定0.1 |
| P-A2 | ImageBind Huge、Best Epoch44、同じMLP設定 |
| 対象 | 固定Train7,997ペア / Validation1,000ペア。Testの特徴・教師は読込なし |
| 推論 | 既存`ProjectionPredictor`: `.eval().requires_grad_(False)`、`torch.inference_mode()` |
| 正規化 | `target_normalization=raw`、`training_output_normalization=none`、評価`as_trained` |
| 教師 | 既存10秒窓のRaw平均、768次元。画像/Audio Encoderは再推論なし |
| Loss | MSE + .1×(1−Cosine)、Norm Loss=0。MSEはペア×768次元の平均 |
| Baseline | Checkpointに保存されたTrain7,997ペアの教師平均。Trainのみから再計算して検証 |
| 実行環境 | CPU、4 threads、推論batch64。W&B無効、モデル・既存成果物は読み取り専用 |

TrainとValのEmbedding評価・各Split内Retrieval・RVQは既存`projection/evaluation.py`・`projection/rvq.py`をそのまま使用しました。
中心化・共通Gallery・標本数調整は独立評価スクリプトで追加集計しています。
以下のEmbedding指標はペア重み、分散はddof=0です。

## Train / Validationの再現性能

比率とRVQ一致率は0–1、Entropyはbitです。RVQ一致率は「位置ごとにToken IDが一致した割合」で、列全体の一致率ではありません。

{comparison}

CLIPのTrain−Val Cosine差は{s['P-A1']['train']['projection']['cosine']-s['P-A1']['val']['projection']['cosine']:.6f}、
ImageBindは{s['P-A2']['train']['projection']['cosine']-s['P-A2']['val']['projection']['cosine']:.6f}でした。
TrainはValより良好ですが、Train Cosineも約0.54/0.57で、64ペア実験のほぼ完全な再現からは遠い状態です。
これを未知画像への汎化不足だけで説明するのは難しく、全件Trainの再現も改善余地があります。

Mean Teacher BaselineのMSE・L2・Norm RMSEを含む全指標は
[集計JSON]({prefix}/analysis/summary.json)に保存しました。
TrainのBaseline MSEは教師の次元別分散平均と数値誤差内で一致します。
Baselineベクトルは両モデル・両Splitで同じ値で、再計算したTrain平均との最大差も両モデル0でした。

## 分散・平均方向・ノルム

Trainの予測/教師分散比はCLIP **{s['P-A1']['train']['projection']['variance_ratio']*100:.2f}%**、
ImageBind **{s['P-A2']['train']['projection']['variance_ratio']*100:.2f}%**。
Valの{s['P-A1']['val']['projection']['variance_ratio']*100:.2f}% / {s['P-A2']['val']['projection']['variance_ratio']*100:.2f}%と近く、
分散縮小は未知画像だけに現れる現象ではありません。出力分散は0ではなく、Baselineからも改善しているため、
入力を完全に無視する定数出力とは区別します。

{md_table(['モデル','Split','条件','ノルム平均','標準偏差','最小','p05','中央値','p95','最大'],norm_rows)}

各予測のTrain教師平均へのL2、予測平均ベクトルとTrain教師平均のL2も上表に示しました。
768次元の予測平均そのものは`analysis/P-A*_{{train,val}}_projection_mean.npy`、
共通のTrain教師平均は`analysis/P-A*_train_mean.npy`です。
各Splitの予測ノルムと中心化Cosineの分布・段別RVQ一致率は次図で確認できます。

![ノルム、中心化Cosine、RVQ段別一致率]({prefix}/plots/train_val.png)

中心化Cosineは、予測と教師の両方から**同じTrain教師平均**を引いて計算しました。
共通平均方向を除いても正の対応が残る一方、個々の差分の再現には不足があります。
中心化後のノルムがいずれかで1e-8以下ならCosine未定義として除外し、0で代用しません。
実予測・教師では4評価とも除外0件でした。
Baselineは中心化すると厳密にゼロなので、Train7,997 / Val1,000件の全件が未定義です。
そのため「Baselineの中心化Cosine=0」という比較はしていません。
この補助指標は翻訳後の幾何であり、元のMusicCoCa/RVQへ中心化ベクトルを入力する変更ではありません。

## Retrieval：候補数を分けた評価

Queryはユニーク画像コンテンツ、GalleryはユニークAudio target keyです。
画像に複数の観測Audio正例がある場合はすべて正例にします。同じEmbedding値でも、異なるAudio targetは別候補に保ちます。
Trainの画像は7,995種類、Audio targetは7,948種類、Valはそれぞれ1,000です。
未観測の対応にも音楽的に妥当な候補があり得るので、すべて意味的な負例とは断定しません。

### 各Split内のGallery（従来と同じfloat32 Cosine）

{md_table(['モデル','Split','条件','画像Query数','Audio候補数','R@1','R@5'],own_rows)}

Trainの候補数が多いため、この表でTrain R@5がValより低いことを汎化の逆転と解釈しません。

### 共通Gallery：Train＋Valの{policy['common_gallery_size']:,} Audio target

{md_table(['モデル','Query Split','条件','R@1（件数）','R@5（件数）'],common_rows)}

Trainのtargetを先に、Valを後に登録し、target keyの重複を除きました。
両Splitで同じ候補集合を使用し、各画像の観測対応を正例とします。候補ベクトルは同じRaw教師です。
メモリを抑えるため64 Queryずつfloat64のCosineを計算し、同点はGallery順の安定ソートとしました。
従来のSplit内評価はfloat32で、共通Galleryとは演算精度と候補集合が異なります。
共通Gallery同士のTrain/Val比較は候補数を揃えていますが、Queryの分布差・正例数差・Seed1つの不確実性は残ります。
Baselineは全Queryへ同じ順位を返すため、Gallery上位targetがどちらのSplitかによってSplit別のヒット数が変わります。
共通Galleryは今回の評価専用で、教師の再学習・Baseline作成にValを使ったわけではありません。

## RVQの集中：全件と同数標本

{md_table(['モデル','Split','条件','ペア数','先頭6段平均Entropy','第1段Token種類','先頭6段列種類','12段列種類'],diversity_rows)}

段別の一致率は各`P-A*_{{train,val}}_rvq/metrics.json`、12段すべての種類数・Entropy・Histogramは
`token_distributions.csv`、整理した全件統計は`analysis/full_token_statistics.csv`にあります。
Trainでも予測Tokenは教師に比べて強く集中しています。

![全件の段別Token Entropy]({prefix}/plots/token_entropy.png)

全件の種類数・経験Entropyは標本数に依存するため、さらにTrainから1,000ペアを非復元抽出し、
seed42–61の20標本を同じインデックスで両モデルへ適用しました。Valは固定1,000件です。
先頭6段Entropyは各標本の段別Entropyを6段平均した値です。

{md_table(['モデル','Split','条件','標本数','Entropy平均','標本間p05–p95','第1段種類数平均'],balanced_rows)}

この調整後も、Trainで教師より予測のEntropy・種類数が小さい状態が残ります。
20標本は重複し得る部分標本なので、p05–p95は標本数感度の範囲であり、独立学習Runの信頼区間ではありません。
ここでの分布は従来と同じペア重みです。共有Audioに対応する複数画像も残し、
RetrievalのGalleryでのAudio重複排除とは集計単位を分けています。
固定インデックス・Pair ID・全段の標本別統計は`analysis/balanced_*`に保存しました。
Token多様性や一致率だけから生成音楽の良否を判定していません。

## 学習ログとの比較

{log_table}

上の各モデルの最初の行は今回と同じBest Epoch、次の行は最終50 Epochの学習ログです。
今回のeval Train値は全行で同じBest Checkpointに固定しています。
同じBest Epochでも学習中Train値と完全には一致しません。学習中はDropout0.1が有効で、
各バッチがその時点の異なる重みを使い、Epoch末尾の固定Bestを全件に適用する今回とは条件が違います。
いずれもペア数による平均で、最終の61件バッチも正しく重み付けされます。
最終Epochとの比較にはEpochそのものの違いもあります。
今回の差だけからDropout単独の影響量を分離したわけではありません。

64ペアOverfitはLR1e-3・Dropout0・weight decay0の新規モデル、500 full-batch更新でした。
本学習はLR1e-4・Dropout0.1・weight decay1e-4、7,997件の複数バッチです。
対応数・正則化・最適化条件が違うため、64件の成功は全件の同程度のfitを保証しません。
それでも現行構造とLossで高精度の記憶が可能なことは、直ちに構造変更へ進む前に最適化を調べる理由になります。

## 仮説と次の実験

| 仮説 | 今回の判断 | 未確定の点 |
| --- | --- | --- |
| A：TrainもValも十分再現できない | 支持。Trainでも教師との方向差・ノルム差・低い分散・低いRVQ一致が残る | 最適化不足だけが原因とは断定できない。正則化・モデル容量・画像から音楽を予測する難しさも候補 |
| B：Trainは高精度だがValだけ低い | 主たる説明として支持されない。Train自体が高精度ではない | Trainの方が少し良く、汎化ギャップをゼロと結論していない。統計的検定もしていない |
| C：Baselineを改善しつつ両Splitで平均的な出力 | 観測と最も直接整合。分散縮小・Token集中は両Splitにある | MSEによる平均化が原因とは未証明。Lossと入力情報・データの曖昧さを分離する対照が必要 |

**次はLearning Rate Ablationを実施する価値があります。今回は実行していません。**
推奨候補は1e-4（既存基準）/3e-4/1e-3です。3e-4は中間条件、1e-3は64ペアで記憶速度を改善した上限側の対照とします。
64件の最適LRがそのまま全件の最適LRとは限らず、高LRがValを悪化させる可能性も含めて比較します。

比較では固定Split・Raw平均教師・現Loss・1024/GELU構造・Dropout0.1・weight decay1e-4・batch64・seed42を維持し、
同じ最大50 Epochと同じBest選択基準を使うのが最初の案です。
LR以外の正則化やLossを同時に変えず、各Bestをeval modeでTrain/Val双方に評価します。
早期停止を使う場合は既存patience10と揃え、到達Epoch・更新回数も明記します。
同条件の1e-4再実行は実行環境・Seed再現を調べる対照になりますが、既存Bestを基準として保持します。
Cosine・MSE・Total Lossに加え、中心化Cosine・分散比・共通Gallery・RVQを併記し、
ノルムやEntropyの増加だけで採用しない方針です。

その後は、同じ教師でMSE/Cosineの重みを少数比較する優先度が高いと考えます。
方向・対応の再現不足が残る場合はContrastive項が次候補ですが、複数正例や意味的に有効な非対応曲を誤って負例にしない設計が必要です。
MLP容量の変更は後順位です。64件の成功は全件の容量不足を否定しませんが、まずLR・正則化・目的関数の影響を分ける方が解釈しやすくなります。
これらの比較・追加学習は今回すべて未実施です。

## 再現と整合性

前回Validationと、予測・教師・Baseline配列の最大絶対差は両モデルとも**0**でした。
既存Embedding指標、Retrieval、RVQ指標も完全一致し、3種類のToken配列も完全一致しました。
[再現検査JSON]({prefix}/analysis/validation_reproduction.json)を保存しています。

元入力{integrity['files']:,}ファイルのサイズ・更新時刻を照合し、{integrity['content_hash_checked']}件はSHA-256も照合、変更0件でした。
全Test配列を内容ハッシュしたという意味ではなく、Test特徴はstatのみです。
使用したTrain/Valキャッシュは既存ローダーで内容SHAも検証しました。

再現コマンド（`magenta-realtime`内、未使用の出力名を指定）：

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 ../.venv-projection/bin/python -B \\
  scripts/art2mus_train_eval.py run \\
  --root outputs/projection/art2mus_train_eval_replay_01
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 ../.venv-projection/bin/python -B \\
  scripts/art2mus_train_eval_report.py \\
  --root outputs/projection/art2mus_train_eval_replay_01 \\
  --document docs/art2mus_train_eval_replay_01.md
```

`run`は評価のみを実行し、既存の出力名を拒否します。
Embeddingと集計は`.venv-projection`、RVQは`.venv`、グラフは前回の独立`.venv-diagnostics-plot`を再利用しています。
既存環境へのパッケージ追加はありません。
Checkpoint SHAはP-A1 `{provenance['models']['P-A1']['sha256']}`、
P-A2 `{provenance['models']['P-A2']['sha256']}`。
CSV SHAは`{provenance['csv_sha256']}`です。

出力：

- `P-A*_train/`・`P-A*_val/`：既存方式のEmbedding指標、サンプル/次元別CSV、予測・教師・Baseline配列。
- 各`*_rvq/`：12段Token、段別一致率、Histogram・種類数・Entropy。
- `analysis/`：比較表、中心化・平均ベクトル・分布、共通GalleryとQuery順位、同数標本統計、学習ログ比較。
- `plots/`：PNG/SVGの比較図。
- `provenance.json`：Checkpoint・元設定・モデル契約・Split・評価条件・ソースSHA。
- `stages/`・`execution.json`：正確なコマンド、環境変数、所要時間、stdout/stderr、終了コード。
- `inputs_before.json`・`input_integrity_after.json`：既存入力の不変性確認。

独立評価スクリプトと6件のテストを追加し、既存の学習・推論・RVQコードは変更していません。
'''
    reports=root/'reports';reports.mkdir(exist_ok=False)
    with doc.open('x') as f:f.write(text)
    with (reports/'report.md').open('x') as f:f.write(text.replace(prefix,'..'))
    table(reports/'train_val_comparison.csv',[dict(zip(['metric','clip_train','clip_val','imagebind_train','imagebind_val'],r)) for r in summary_rows])
    save(reports/'environment.json',{'python':sys.version,'numpy':np.__version__,
        'torch':importlib.metadata.version('torch'),'device':'cpu','threads':4,'training':False,
        'scripts':{str(p.relative_to(REPO)):digest(p) for p in [REPO/'scripts/art2mus_train_eval.py',Path(__file__),REPO/'tests/test_art2mus_train_eval.py']}})
    print(doc)


if __name__=='__main__':
    main()
