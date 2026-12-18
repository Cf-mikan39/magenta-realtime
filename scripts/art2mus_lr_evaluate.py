"""Post-training Train/Val evaluation only; invoked manually after LR training.

Reuse canonical evaluation/RVQ and AGENTS11 metrics, shared-gallery and plots.
No Test switch, training call, or assertions against old model predictions.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts import art2mus_projection_experiment as runner
from scripts.art2mus_postval import array, digest, read, save, table
from scripts.art2mus_train_eval import (MODELS, SPLITS, balanced_token_stats,
    embedding_extra, plots, samples, shared_retrieval, checked_arrays)


def commands(training,caches,out):
    result=[]
    for model,encoder in MODELS.items():
        for split in SPLITS:
            dest=out/(model+'_'+split)
            result.append((dest.name,runner.PROJ,['-m','projection','evaluate','--checkpoint',training/model/'best.pt',
                '--image-cache',caches/(encoder+'_cache'),'--audio-cache',caches/'audio_cache',
                '--split',split,'--device','cpu','--output-dir',dest]))
            result.append((dest.name+'_rvq',runner.MRT,['-m','projection','rvq','--input-dir',dest,
                                                    '--output-dir',out/(dest.name+'_rvq')]))
    result.append(('analysis',runner.PROJ,[str(Path(__file__).resolve()),'analyze','--output-dir',out]))
    result.append(('plots',REPO.parent/'.venv-diagnostics-plot/bin/python',
                   [str(Path(__file__).resolve()),'plots','--output-dir',out]))
    return result


def run(training,caches,out,dry_run=False):
    from scripts.art2mus_lr_ablation import protected_output
    protected_output(out)
    pending=[str(training/m/'best.pt') for m in MODELS if not (training/m/'best.pt').is_file()]
    planned=commands(training,caches,out)
    if dry_run:
        import json
        print(json.dumps({'pending_user_training':pending,'evaluation_device':'cpu','splits':list(SPLITS),
            'commands':[[str(python),'-B',*map(str,argv)] for _,python,argv in planned]},indent=2))
        return
    if pending:
        raise ValueError('Complete both model trainings first: '+', '.join(pending))
    from projection.training import load_checkpoint
    from projection.cache import paired_caches
    models={}
    for model,encoder in MODELS.items():
        checkpoint=training/model/'best.pt';cp=load_checkpoint(checkpoint)
        image,audio=paired_caches(caches/(encoder+'_cache'),caches/'audio_cache')
        identifiers={'image':image.manifest['fingerprint'],'audio':audio.manifest['fingerprint']}
        if cp['cache_ids']!=identifiers or cp['config']['target_normalization']!='raw' or cp['config']['training_output_normalization']!='none':
            raise ValueError('Checkpoint cache/normalization mismatch')
        models[model]={'checkpoint':str(checkpoint),'sha256':digest(checkpoint),'epoch':cp['epoch'],
            'config':cp['config'],'cache_ids':identifiers}
    out.mkdir(parents=True,exist_ok=False)
    save(out/'provenance.json',{'training_root':str(training),'cache_root':str(caches),'models':models,
         'device':'cpu','split_counts':SPLITS,'test_features_read':0,'training':False})
    for name,python,argv in planned:
        runner.step(out,name,python,argv,gpu=False)
    for model,info in models.items():
        if digest(Path(info['checkpoint']))!=info['sha256']:
            raise ValueError('Checkpoint changed during evaluation')
    save(out/'complete.json',{'status':'complete','training':False,'test_features_read':0})


def analyze(out):
    destination=out/'analysis';destination.mkdir(exist_ok=False)
    provenance=read(out/'provenance.json');summary={};flat=[];token_rows=[];gallery=[];keys=[];seen=set();loaded={}
    for model in MODELS:
        summary[model]={}
        loss=provenance['models'][model]['config']['loss']
        train_mean=None
        for split in SPLITS:
            src=out/(model+'_'+split)
            a=checked_arrays(src,read(src/'evaluation.json'));rows=samples(src/'samples.csv')
            if len(rows)!=SPLITS[split] or any(r['split']!=split for r in rows):
                raise ValueError('Wrong evaluation split/count')
            if train_mean is None:
                train_mean=a['teachers.npy'].astype(np.float64).mean(0).astype(np.float32)
            if not np.array_equal(a['baseline.npy'],np.broadcast_to(train_mean,a['baseline.npy'].shape)):
                raise ValueError('Baseline must be the common Train-only teacher mean')
            source=read(src/'metrics.json');q=read(out/(src.name+'_rvq')/'metrics.json')
            value={'projection':embedding_extra(a['predictions.npy'],a['teachers.npy'],train_mean,loss),
                   'baseline':embedding_extra(a['baseline.npy'],a['teachers.npy'],train_mean,loss),
                   'retrieval':source['retrieval'],'baseline_retrieval':source['baseline_retrieval'],'rvq':q}
            summary[model][split]=value;loaded[model,split]=(a,rows)
            for group in ('predicted','teacher','baseline'):
                token=np.load(out/(src.name+'_rvq')/(group+'_tokens.npy'),allow_pickle=False)
                stats=balanced_token_stats(token)
                for stat in stats:
                    token_rows.append({'model':model,'split':split,'group':group,'count':len(token),**stat})
                if group=='predicted':
                    entropy=float(np.mean([r['entropy_bits'] for r in stats[:6]]))
                    unique_first=int(stats[0]['unique_tokens'])
                    sequences=len(np.unique(token[:,:6],axis=0))
            p=value['projection']
            flat.append({'model':model,'split':split,'best_epoch':provenance['models'][model]['epoch'],
                'learning_rate':provenance['models'][model]['config']['training']['learning_rate'],
                **{k:p[k] for k in ('total_loss','mse','cosine','norm_rmse','variance_ratio')},
                'centered_cosine':p['centered_cosine']['distribution'].get('mean'),
                'predicted_norm':p['predicted_norm']['mean'],'l2':p['l2']['mean'],
                'recall_at_1':source['retrieval']['recall_at_1'],'recall_at_5':source['retrieval']['recall_at_5'],
                'gallery_size':source['retrieval']['gallery_size'],'rvq_first_6':q['predicted']['match_rate_first_6'],
                'rvq_12':q['predicted']['match_rate_12'],'entropy_first_6':entropy,
                'level1_unique_tokens':unique_first,'unique_sequences_first_6':sequences})
            array(destination/(model+'_'+split+'_predicted_mean.npy'),a['predictions.npy'].astype(np.float64).mean(0))
            if model=='P-A1':
                for row,t in zip(rows,a['teachers.npy']):
                    if row['audio_key'] not in seen:
                        seen.add(row['audio_key']);keys.append(row['audio_key']);gallery.append(t)
    common={};gallery=np.stack(gallery)
    for model in MODELS:
        common[model]={}
        for split in SPLITS:
            a,rows=loaded[model,split];common[model][split]={}
            for group,file in [('projection','predictions.npy'),('baseline','baseline.npy')]:
                common[model][split][group],_=shared_retrieval(a[file],rows,gallery,keys)
    save(destination/'summary.json',summary)
    save(destination/'common_retrieval.json',common)
    table(destination/'comparison.csv',flat)
    table(destination/'full_token_statistics.csv',token_rows)
    with (out/'metrics.md').open('x') as f:
        fields=list(flat[0])
        f.write('# Fixed Best Train / Validation metrics\n\n')
        f.write('| '+' | '.join(fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n')
        for row in flat:f.write('| '+' | '.join(str(row[k]) for k in fields)+' |\n')
        f.write('\nRetrieval uses unique images and unique Audio targets. Own-split gallery sizes differ; common_gallery metrics are in analysis/common_retrieval.json.\n')
        f.write('Centered cosine excludes samples with either centered norm <=1e-8; zero centered baseline has no defined cosine. Token entropy and variance alone do not establish music quality.\n')


def compare(root,dry_run=False):
    from scripts.art2mus_lr_ablation import protected_output
    baseline=REPO/'outputs/projection/art2mus_train_eval_01'
    inputs={'original_lr1e4':baseline,'LR-A1':root/'lr3e4/evaluation','LR-A2':root/'lr1e3/evaluation'}
    if (root/'lr1e4/evaluation/complete.json').is_file():inputs['LR-A0_replay']=root/'lr1e4/evaluation'
    if dry_run:
        print('COMPARE ONLY:',{k:str(v/'analysis/summary.json') for k,v in inputs.items()});return
    out=protected_output(root/'comparison')
    rows=[];references=[]
    for label,source in inputs.items():
        summary=read(source/'analysis/summary.json')
        token=samples(source/'analysis/full_token_statistics.csv')
        shared=read(source/'analysis/common_retrieval.json')
        for model in MODELS:
            for split in SPLITS:
                v=summary[model][split];p=v['projection']
                tok=[r for r in token if r['model']==model and r['split']==split and r['group']=='predicted']
                level_key='level' if 'level' in tok[0] else 'level_1based'
                rows.append({'condition':label,'model':model,'split':split,
                    **{k:p[k] for k in ('total_loss','mse','cosine','variance_ratio')},
                    'centered_cosine':p['centered_cosine']['distribution'].get('mean'),
                    'predicted_norm':p['predicted_norm']['mean'],
                    'rvq_first_6':v['rvq']['predicted']['match_rate_first_6'],'rvq_12':v['rvq']['predicted']['match_rate_12'],
                    'entropy_first_6':float(np.mean([float(r['entropy_bits']) for r in tok if int(r[level_key])<=6])),
                    'level1_unique_tokens':int(next(r for r in tok if int(r[level_key])==1)['unique_tokens']),
                    'common_r_at_1':shared[model][split]['projection']['recall_at_1'],
                    'common_r_at_5':shared[model][split]['projection']['recall_at_5']})
        references.append({'condition':label,'summary':str(source/'analysis/summary.json'),'sha256':digest(source/'analysis/summary.json')})
    out.mkdir(parents=True,exist_ok=False)
    table(out/'comparison.csv',rows);save(out/'sources.json',references)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('analyze','plots'))
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();globals()[args.phase](args.output_dir.resolve())
