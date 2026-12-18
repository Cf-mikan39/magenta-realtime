"""Post-user-run Loss comparison, reference metrics and automatic figures/report.

No model inference/training. Runs on saved Train/Val results only. Matplotlib is
imported only by the final report worker in the separate plotting environment.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.art2mus_postval import read,save,table,digest
from scripts.art2mus_train_eval import samples,MODELS,SPLITS

BASELINE=REPO/'outputs/projection/art2mus_train_eval_01'


def loss_values(mse,cosine,weight):
    cos_loss=1.-cosine
    return {'mse':mse,'cosine':cosine,'cosine_loss':cos_loss,'cosine_weight':weight,
            'mse_contribution':mse,'weighted_cosine_contribution':weight*cos_loss,
            'training_weighted_total_loss':mse+weight*cos_loss,
            'reference_loss':mse+.1*cos_loss}


def result_rows(evaluation,label,weight):
    summary=read(evaluation/'analysis/summary.json')
    shared=read(evaluation/'analysis/common_retrieval.json')
    stats=samples(evaluation/'analysis/full_token_statistics.csv')
    provenance=read(evaluation/'provenance.json')
    rows=[]
    for model in MODELS:
        for split in SPLITS:
            v=summary[model][split];p=v['projection'];baseline=v['baseline']
            loss=loss_values(p['mse'],p['cosine'],weight)
            if abs(loss['training_weighted_total_loss']-p['total_loss'])>1e-10:
                raise ValueError('Stored weighted loss differs from specified cosine weight')
            ds=[r for r in stats if r['model']==model and r['split']==split and r['group']=='predicted']
            tokens=np.load(evaluation/(model+'_'+split+'_rvq')/'predicted_tokens.npy',allow_pickle=False)
            first=next(r for r in ds if int(r['level'])==1)
            common=shared[model][split]['projection']
            rows.append({'condition':label,'model':model,'split':split,
                'best_epoch':provenance['models'][model]['epoch'],**loss,
                'centered_cosine':p['centered_cosine']['distribution'].get('mean'),
                'l2':p['l2']['mean'],'norm_rmse':p['norm_rmse'],
                'predicted_norm':p['predicted_norm']['mean'],'teacher_norm':p['teacher_norm']['mean'],
                'predicted_variance':p['predicted_variance_mean'],'teacher_variance':p['teacher_variance_mean'],
                'variance_ratio':p['variance_ratio'],'baseline_mse':baseline['mse'],'baseline_cosine':baseline['cosine'],
                'baseline_reference_loss':baseline['mse']+.1*(1-baseline['cosine']),
                'recall_at_1':v['retrieval']['recall_at_1'],'recall_at_5':v['retrieval']['recall_at_5'],
                'own_gallery_size':v['retrieval']['gallery_size'],'common_recall_at_1':common['recall_at_1'],
                'common_recall_at_5':common['recall_at_5'],'common_gallery_size':common['gallery_size'],
                'rvq_first_6':v['rvq']['predicted']['match_rate_first_6'],'rvq_12':v['rvq']['predicted']['match_rate_12'],
                'entropy_first_6':float(np.mean([float(r['entropy_bits']) for r in ds if int(r['level'])<=6])),
                'level1_unique_tokens':int(first['unique_tokens']),
                'unique_sequences_first_6':len(np.unique(tokens[:,:6],axis=0)),
                'unique_sequences_12':len(np.unique(tokens,axis=0)),
                'centered_cosine_excluded':p['centered_cosine']['excluded']})
    return rows


def augment_evaluation(evaluation,weight):
    if read(evaluation/'complete.json')['status']!='complete':raise ValueError('Detailed evaluation incomplete')
    provenance=read(evaluation/'provenance.json')
    if any(m['config']['loss']!={'mse_weight':1.,'cosine_weight':weight,'norm_weight':0.} for m in provenance['models'].values()):
        raise ValueError('Wrong loss settings in evaluated checkpoints')
    rows=result_rows(evaluation,'cos'+str(weight),weight)
    table(evaluation/'analysis/loss_comparison.csv',rows)
    save(evaluation/'analysis/loss_comparison.json',{'rows':rows,
        'selection':'Best chosen by each run own weighted Validation loss',
        'comparison':'reference_loss = MSE + 0.1*(1-cosine), calculated on selected Best; never reselection',
        'weighted_losses_comparable_between_conditions':False,'test_features_read':0})
    tracked=['analysis/summary.json','analysis/common_retrieval.json','analysis/loss_comparison.csv',
             'analysis/loss_comparison.json','provenance.json','complete.json']
    save(evaluation/'loss_evaluation_complete.json',{'status':'complete','cosine_weight':weight,
         'sha256':{name:digest(evaluation/name) for name in tracked}})


def collect(root,baseline=BASELINE):
    from scripts.art2mus_loss_ablation import CONDITIONS,validate_training
    rows=result_rows(baseline,'existing_baseline',.1);sources=[]
    reproduction={}
    for weight,(identifier,key) in CONDITIONS.items():
        run=root/key;validate_training(run,weight);ev=run/'evaluation'
        done=read(ev/'loss_evaluation_complete.json')
        if done['status']!='complete' or done['cosine_weight']!=weight:raise ValueError('Loss evaluation incomplete')
        for file,sha in done['sha256'].items():
            if digest(ev/file)!=sha:raise ValueError('Completed evaluation changed: '+file)
        rows+=result_rows(ev,identifier,weight)
        sources.append({'condition':identifier,'evaluation':str(ev),'summary_sha256':digest(ev/'analysis/summary.json'),
                        'training_marker_sha256':digest(run/'training_complete.json')})
        if weight==.1:
            for model in MODELS:
                equal={};differences={}
                for split in SPLITS:
                    for file in ('predictions.npy','teachers.npy','baseline.npy'):
                        a=np.load(baseline/(model+'_'+split)/file,allow_pickle=False)
                        b=np.load(ev/(model+'_'+split)/file,allow_pickle=False)
                        if a.shape!=b.shape:raise ValueError('Baseline reproduction has different sample shape')
                        equal[split+'/'+file]=bool(np.array_equal(a,b))
                        differences[split+'/'+file]=float(np.max(np.abs(a.astype(np.float64)-b)))
                reproduction[model]={'arrays_equal':equal,'max_absolute_difference':differences}
    # The comparison must have common data/cache identities, not just a matching N.
    expected=read(baseline/'P-A1_val/evaluation.json')['cache_ids']['audio']
    for source in sources:
        p=read(Path(source['evaluation'])/'provenance.json')
        if any(m['cache_ids']['audio']!=expected for m in p['models'].values()):raise ValueError('Teacher cache changed')
        for model in MODELS:
            old=read(baseline/(model+'_val')/'evaluation.json')['cache_ids']
            if p['models'][model]['cache_ids']!=old:raise ValueError('Image/teacher cache differs from baseline')
    return rows,sources,reproduction


def compare(root,document,dry_run=False):
    from scripts.art2mus_loss_ablation import guard_output,CONDITIONS,run_logged
    if dry_run:
        print('COMPARE/REPORT PLANNED:',[str(root/key/'evaluation') for _,key in CONDITIONS.values()],str(document))
        return
    destination=guard_output(root/'comparison')
    if document.exists():raise ValueError('Result report already exists; choose --report')
    rows,sources,reproduction=collect(root)
    destination.mkdir(parents=True,exist_ok=False)
    table(destination/'comparison.csv',rows)
    save(destination/'comparison.json',{'rows':rows,'sources':sources,'reproduction_cos01':reproduction,
         'primary_loss':'reference_loss; common coefficient0.1',
         'warning':'training_weighted_total_loss is a within-run quantity; do not rank across different weights'})
    command=[str(REPO.parent/'.venv-diagnostics-plot/bin/python'),'-B',str(Path(__file__).resolve()),
             '--run-root',str(root),'--report',str(document)]
    run_logged(root,'result_report',command)
    save(destination/'complete.json',{'status':'complete','document':str(document),'document_sha256':digest(document),
                                    'training':False,'test_features_read':0})


def markdown_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(v) for v in row)+' |' for row in rows])


def render_plots(root,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.art2mus_loss_ablation import CONDITIONS
    out=root/'comparison/plots';out.mkdir(exist_ok=False)
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for j,model in enumerate(MODELS):
        for split,style in [('train','-'),('val','--')]:
            rs=[next(r for r in rows if r['model']==model and r['split']==split and r['condition']==identifier) for identifier,_ in CONDITIONS.values()]
            for ax,key in zip(axes[j],('cosine','reference_loss','variance_ratio')):
                ax.plot([.1,.5,1.],[r[key] for r in rs],style,marker='o',label=split)
                ax.set(xlabel='Cosine loss weight',ylabel=key,title=model);ax.grid(alpha=.2);ax.legend()
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/('selected_best.'+ext),dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for j,model in enumerate(MODELS):
        for weight,(_,key) in CONDITIONS.items():
            h=samples(root/key/model/'loss_components.csv');best=read(root/key/model/'summary.json')['best_epoch']
            for ax,metric in zip(axes[j],('val_reference_loss','val_cosine_loss')):
                epoch=[int(r['epoch']) for r in h];values=[float(r[metric]) for r in h]
                ax.plot(epoch,values,label=f'weight={weight}')
                ix=epoch.index(best);ax.scatter([best],[values[ix]],s=30)
                ax.set(xlabel='Epoch',ylabel=metric,title=model);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Dots: best epoch selected using own weighted loss, not reference-loss reselection')
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/('learning_history.'+ext),dpi=160)
    plt.close(fig)


def write_report(root,document):
    from scripts.art2mus_loss_ablation import CONDITIONS
    obj=read(root/'comparison/comparison.json');rows=obj['rows']
    render_plots(root,rows)
    primary=[];losses=[];secondary=[];analysis=[];timeline=[]
    for split in SPLITS:
        for model in MODELS:
            base=next(r for r in rows if r['model']==model and r['split']==split and r['condition']=='existing_baseline')
            for r in [r for r in rows if r['model']==model and r['split']==split]:
                primary.append([split,model,r['condition'],r['cosine_weight'],r['best_epoch'],
                    f"{r['reference_loss']:.6f}",f"{r['mse']:.6f}",f"{r['cosine']:.6f}",
                    '-' if r['centered_cosine'] is None else f"{r['centered_cosine']:.6f}",f"{r['rvq_first_6']*100:.3f}%"])
                losses.append([split,model,r['condition'],f"{r['training_weighted_total_loss']:.6f}",
                               f"{r['mse_contribution']:.6f}",f"{r['weighted_cosine_contribution']:.6f}",f"{r['reference_loss']:.6f}"])
                secondary.append([split,model,r['condition'],f"{r['predicted_norm']:.4f}",f"{r['norm_rmse']:.4f}",
                    f"{r['variance_ratio']*100:.3f}%",f"{r['entropy_first_6']:.4f}",r['level1_unique_tokens'],r['unique_sequences_first_6'],
                    f"{r['common_recall_at_1']*100:.3f}%",f"{r['common_recall_at_5']*100:.3f}%"])
                if r['condition'] not in ('existing_baseline','L-A0'):
                    center_delta=None if r['centered_cosine'] is None or base['centered_cosine'] is None else r['centered_cosine']-base['centered_cosine']
                    analysis.append(f"- {split} / {model} / {r['condition']}: 基準比Cosine {r['cosine']-base['cosine']:+.6f}、中心化Cosine {center_delta if center_delta is not None else '未定義'}、MSE {r['mse']-base['mse']:+.6f}、Reference Loss {r['reference_loss']-base['reference_loss']:+.6f}、先頭6段RVQ {(r['rvq_first_6']-base['rvq_first_6'])*100:+.3f} pp。")
    for weight,(identifier,key) in CONDITIONS.items():
        marker=read(root/key/'training_complete.json')
        for model,r in marker['models'].items():
            timeline.append([identifier,model,r['best_epoch'],r['last_epoch'],r['best_optimizer_updates'],r['optimizer_updates'],f"{r['epoch_seconds_sum']:.2f}"])
    import os
    def relative(path):return os.path.relpath(path,document.parent)
    graph=relative(root/'comparison/plots')
    improvements=[]
    for model in MODELS:
        base=next(r for r in rows if r['model']==model and r['split']=='val' and r['condition']=='existing_baseline')
        candidates=[r for r in rows if r['model']==model and r['split']=='val' and r['condition'] in ('L-A0','L-A1','L-A2')]
        ranked=min(candidates,key=lambda r:r['reference_loss'])
        improvements.append(f"{model}の選択済みBestのうちReference Lossが最小の条件は{ranked['condition']}（{ranked['reference_loss']:.6f}、旧基準比{ranked['reference_loss']-base['reference_loss']:+.6f}）。これは共通指標上の比較で、各RunのBest Epochは変更していません。")
    report=f'''# Art2Mus Cosine Loss重み比較：実行結果

## 比較の前提

ユーザーが実行した6学習とTrain/Validation評価の保存結果から生成しました。
MSE重み1、Cosine重み0.1/0.5/1.0、Norm Loss0。LR1e-4、Hidden1024、Dropout0.1、AdamW/weight decay1e-4、最大50 Epoch、patience10、seed42です。
既存のSplit・Raw平均教師・画像特徴キャッシュを再利用しています。Test評価・音楽生成は含みません。

**RunのBestは自身のWeighted Validation Total Loss最小で選択済みです。Weighted Total Lossは定義が違うため条件間で順位付けしません。**
共通のReference Loss=MSE+0.1×(1−Cosine)を、選択済みBestへ計算しています。事後的なBest再選択ではありません。

{chr(10).join(improvements)}

## 共通指標によるTrain / Validation比較

{markdown_table(['Split','Model','条件','Cos重み','Best Epoch','Reference Loss ↓','MSE ↓','Cosine ↑','中心化Cosine ↑','RVQ先頭6一致'],primary)}

中心化は同じTrain教師平均を予測・教師から引き、いずれかのノルムが1e-8以下なら未定義として除外します。
中心化Baselineはゼロなので未定義であり、Cosine=0で補完していません。除外数はcomparison.csvに保存しています。

## Loss成分（Weighted TotalはRun内の値）

{markdown_table(['Split','Model','条件','Weighted Total（非横比較）','MSE寄与','重み付きCos寄与','共通Reference'],losses)}

Epochごとの両Loss・MSE/Cosine成分・累積更新数・時間・Best/Early Stopping情報は各モデルのloss_components.csvへ保存しました。

## ノルム・分散・Token多様性・共通Gallery

{markdown_table(['Split','Model','条件','予測ノルム','Norm RMSE','分散/教師','6段平均Entropy','第1段種類','6段列種類','共通R@1','共通R@5'],secondary)}

Galleryは全条件で同じTrain+ValidationのユニークAudio target、複数の観測正例を保持します。
Split内Retrievalと共通Galleryの両方をcomparison.csvへ保存しました。Train/ValのSplit内候補数は違うため、直接大小を比べません。
Token分布は各LRと同様にペア単位です。異なる条件の同じSplitは同数ですが、Train7,997とVal1,000の種類数・経験Entropyは標本数の影響を受けます。
RVQはRaw予測/教師の同一量子器で計算した位置一致率です。12段一致・段別一致・各段Histogram/Entropy・Token列は各evaluation/*_rvq/にあります。
ノルム・分散・Entropyの増加だけでは音楽スタイルの改善と判断できません。

## 指標の変化と検討点

以下は旧Baselineに対する数値差です。単一Seedの記述で、有意差の主張ではありません。

{chr(10).join(analysis)}

1. **方向一致**：上表のVal Cosineを確認し、Trainだけの改善と区別します。
2. **教師平均からの差分**：中心化CosineのTrain/Val両方を確認し、共通平均方向の再現だけで改善としません。
3. **MSE・ノルムとの交換条件**：Cosineだけの上昇、MSE悪化、Reference Loss、Norm RMSEを併記しています。
4. **分散縮小**：予測/教師分散比の回復が方向・取得・RVQの改善を伴うかを確認します。
5. **Token集中・再現**：Entropy・種類数と位置一致率を合わせて確認し、音質と同一視しません。
6. **Encoder差**：CLIP/ImageBindの旧基準比を別々に見る必要があります。Art2MusのImageBind依存の対応選定バイアスも残ります。
7. **次のLoss**：方向・中心化・取得・RVQの改善が乏しい場合、複数正例と意味的な偽負例に注意したContrastive項の比較が候補です。今回だけでMSE回帰が原因と断定しません。

## 学習期間と再現性

{markdown_table(['条件','Model','Best Epoch','終了Epoch','Best更新数','総更新数','Epoch時間合計 秒'],timeline)}

L-A0の旧基準との評価配列一致・最大差はcomparison.jsonのreproduction_cos01に保存しました。
{obj['reproduction_cos01']}

![選択済みBestの共通指標]({graph}/selected_best.png)
![学習履歴：共通ReferenceとCosine Loss]({graph}/learning_history.png)

図の点は各Run自身のWeighted Total Lossで選んだBestです。Reference Loss最小へ選び直していません。
各Runで早期停止が違えば更新回数も異なり、同じ更新回数での記憶容量比較とは区別します。
元の学習・評価成果物と既存Baselineは変更していません。集計は保存済み配列と数値から行っています。
'''
    document.parent.mkdir(parents=True,exist_ok=True)
    with document.open('x') as f:f.write(report)
    # Keep a second copy with figure paths resolved from comparison/.
    with (root/'comparison/report.md').open('x') as f:f.write(report.replace(graph,'plots'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args();write_report(args.run_root.resolve(),args.report.resolve())
