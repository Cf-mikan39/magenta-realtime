"""AGENTS11: frozen Best checkpoints, Train/Val evaluation only; never training.

Run with Projection Python; RVQ and plotting use their separate environments.
Original evaluation/RVQ implementations remain unchanged. New output required.
"""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.art2mus_postval import CACHES, CSV, CSV_SHA, TRAIN, array, digest, read, save, table
from scripts.art2mus_diagnostics import checked_arrays, describe, snapshot, token_metrics

MODELS={'P-A1':'clip','P-A2':'imagebind'}
SPLITS={'train':7997,'val':1000}
CENTER_EPS=1e-8


def samples(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def centered_cosines(predicted,teacher,train_mean,epsilon=CENTER_EPS):
    p=np.asarray(predicted,np.float64)-train_mean
    t=np.asarray(teacher,np.float64)-train_mean
    pn,tn=np.linalg.norm(p,axis=1),np.linalg.norm(t,axis=1)
    valid=(pn>epsilon)&(tn>epsilon)
    values=np.full(len(p),np.nan)
    values[valid]=np.clip(np.sum(p[valid]*t[valid],axis=1)/(pn[valid]*tn[valid]),-1,1)
    return values,{'distribution':describe(values),'valid':int(valid.sum()),
        'excluded':int((~valid).sum()),'small_prediction':int((pn<=epsilon).sum()),
        'small_teacher':int((tn<=epsilon).sum()),'epsilon_absolute':epsilon,
        'policy':'subtract the same saved Train mean from both; exclude cosine if either norm <= epsilon; no zero cosine imputation'}


def shared_retrieval(predicted,rows,gallery,gallery_keys,chunk=64):
    """Float64 cosine, stable gallery-order ties, one query per image content.

    All observed positives for the image remain positive; duplicate target keys
    are removed by the caller. The gallery must contain every positive key.
    """
    if chunk<1 or len(gallery_keys)!=len(gallery) or len(set(gallery_keys))!=len(gallery):
        raise ValueError('Invalid common gallery/chunk')
    gallery=np.asarray(gallery,np.float64)
    gn=np.linalg.norm(gallery,axis=1)
    if np.any(gn<=1e-12):
        raise ValueError('Zero gallery embedding')
    gallery=gallery/gn[:,None]
    key_indices={k:i for i,k in enumerate(gallery_keys)}
    queries={};positives=defaultdict(set)
    for i,row in enumerate(rows):
        queries.setdefault(row['image_key'],i)
        if row['audio_key'] not in key_indices:
            raise ValueError('Positive missing from common gallery')
        positives[row['image_key']].add(key_indices[row['audio_key']])
    keys=list(queries)
    q=np.asarray(predicted,np.float64)[list(queries.values())]
    norms=np.linalg.norm(q,axis=1)
    valid=norms>1e-12
    q[valid]/=norms[valid,None]
    hits={1:0,5:0};details=[]
    # Constant mean baseline uses one ranking, with image-specific positives.
    constant=np.array_equal(q,np.broadcast_to(q[0],q.shape))
    ranking_constant=np.argsort(-(gallery@q[0]),kind='stable') if constant and valid[0] else None
    for start in range(0,len(q),chunk):
        scores=None if constant else q[start:start+chunk]@gallery.T
        for j,key in enumerate(keys[start:start+chunk]):
            i=start+j
            if not valid[i]:
                details.append({'image_key':key,'defined':False,'positive_count':len(positives[key]),'rank':None})
                continue
            order=ranking_constant if constant else np.argsort(-scores[j],kind='stable')
            locations=np.flatnonzero(np.isin(order,list(positives[key])))
            rank=int(locations[0])+1
            for k in hits:
                hits[k]+=rank<=k
            details.append({'image_key':key,'defined':True,'positive_count':len(positives[key]),'rank':rank})
    count=int(valid.sum())
    return {'recall_at_1':hits[1]/count if count else None,
            'recall_at_5':hits[5]/count if count else None,
            'hits_at_1':hits[1],'hits_at_5':hits[5],'unique_images':len(keys),
            'defined_queries':count,'undefined_zero_queries':len(keys)-count,
            'gallery_size':len(gallery),'dtype':'float64 cosine; stable gallery-order ties',
            'positive_definition':'all observed Audio target keys for the image content in the evaluated split',
            'chunk':chunk},details


def embedding_extra(p,t,mean,loss):
    p,t=np.asarray(p,np.float64),np.asarray(t,np.float64)
    pn,tn=np.linalg.norm(p,axis=1),np.linalg.norm(t,axis=1)
    cosine=np.clip(np.sum(p*t,axis=1)/(pn*tn),-1,1)
    mse=float(np.mean((p-t)**2))
    norm_sq=float(np.mean((pn-tn)**2))
    pv,tv=p.var(0),t.var(0)
    _,centered=centered_cosines(p,t,mean)
    return {'mse':mse,'cosine':float(cosine.mean()),
            'total_loss':float(loss['mse_weight']*mse+loss['cosine_weight']*(1-cosine.mean())+loss['norm_weight']*norm_sq),
            'l2':describe(np.linalg.norm(p-t,axis=1)),'norm_rmse':float(np.sqrt(norm_sq)),
            'predicted_norm':describe(pn),'teacher_norm':describe(tn),
            'predicted_variance_mean':float(pv.mean()),'teacher_variance_mean':float(tv.mean()),
            'variance_ratio':float(pv.mean()/tv.mean()),'centered_cosine':centered,
            'distance_to_train_mean':describe(np.linalg.norm(p-mean,axis=1)),
            'mean_vector_distance_to_train_mean':float(np.linalg.norm(p.mean(0)-mean)),
            'mean_vector_norm':float(np.linalg.norm(p.mean(0)))}


def prepare(root):
    if digest(CSV)!=CSV_SHA:
        raise ValueError('Fixed CSV changed')
    root.mkdir(parents=True,exist_ok=False)
    previous=REPO/'outputs/projection/art2mus_diagnostics_01'
    protected=read(previous/'inputs_before.json')
    for path in previous.rglob('*'):
        if path.is_file():
            protected[str(path)]={'sha256':'capture'} if path.suffix not in ('.npy','.wav','.mp3') else {}
    for path in (REPO/'docs').glob('*.md'):
        protected[str(path)]={'sha256':'capture'}
    save(root/'inputs_before.json',snapshot(protected))
    from projection.training import load_checkpoint
    records={}
    for name,encoder in MODELS.items():
        path=TRAIN/name/'best.pt';cp=load_checkpoint(path)
        assert cp['epoch']=={'P-A1':47,'P-A2':44}[name]
        assert cp['config']['target_normalization']=='raw'
        assert cp['config']['training_output_normalization']=='none'
        records[name]={'checkpoint':str(path),'sha256':digest(path),'epoch':cp['epoch'],
            'config':cp['config'],'model_config':cp['model_config'],'image_contract':cp['image_contract'],
            'audio_contract':cp['audio_contract'],'cache_ids':cp['cache_ids']}
    save(root/'provenance.json',{'models':records,'csv':str(CSV),'csv_sha256':digest(CSV),
        'splits':SPLITS,'test_features_read':0,'mode':'eval; torch.inference_mode; no gradients or training',
        'normalization':'as_trained; raw teachers, no output normalization',
        'baseline':'saved Train 7997-pair mean; recomputed from Train only and checked',
        'device':'cpu','threads':4,'batch_size':64,'tracking':'disabled',
        'source_sha256':{str(p.relative_to(REPO)):digest(p) for p in [Path(__file__),
            REPO/'projection/evaluation.py',REPO/'projection/inference.py',REPO/'projection/rvq.py']}})


def evaluate(root,name,split):
    import torch
    from projection.evaluation import evaluate as original_evaluate
    from projection.inference import ProjectionPredictor
    if split not in SPLITS:
        raise ValueError('Only Train/Validation allowed')
    torch.set_num_threads(4)
    cp=TRAIN/name/'best.pt'
    predictor=ProjectionPredictor(cp,'cpu')
    assert not predictor.model.training and all(not p.requires_grad for p in predictor.model.parameters())
    encoder=MODELS[name]
    metrics=original_evaluate(cp,CACHES/(encoder+'_cache'),CACHES/'audio_cache',
        root/(name+'_'+split),split=split,output_normalization='as_trained',device='cpu',batch_size=64)
    assert metrics['projection']['count']==SPLITS[split]
    print(name,split,metrics,flush=True)


def rvq(root):
    from projection.rvq import quantize_results
    for name in MODELS:
        for split in SPLITS:
            source=root/(name+'_'+split)
            metrics=quantize_results(source,root/(source.name+'_rvq'))
            print(source.name,metrics,flush=True)


def balanced_token_stats(tokens):
    rows=[]
    for level in range(12):
        counts=np.bincount(tokens[:,level],minlength=1024)
        prob=counts[counts>0]/len(tokens)
        rows.append({'level':level+1,'unique_tokens':len(prob),'entropy_bits':float(-np.sum(prob*np.log2(prob))),
                     'top_fraction':float(prob.max())})
    return rows


def analyze(root):
    out=root/'analysis';out.mkdir(exist_ok=False)
    loaded={};summary={};comparison=[];reproduced={};history=[]
    pinfo=read(root/'provenance.json')
    for name in MODELS:
        summary[name]={}
        for split in SPLITS:
            src=root/(name+'_'+split)
            meta=read(src/'evaluation.json')
            a=checked_arrays(src,meta)
            rows=samples(src/'samples.csv')
            assert len(rows)==SPLITS[split] and all(r['split']==split for r in rows)
            loaded[name,split]=(a,rows)
        a,_=loaded[name,'train']
        mean=a['baseline.npy'][0]
        recomputed=a['teachers.npy'].astype(np.float64).mean(0).astype(np.float32)
        if not np.allclose(mean,recomputed,atol=1e-7,rtol=1e-7):
            raise ValueError('Saved baseline differs from Train-only mean')
        summary[name]['baseline_train_mean_max_abs_difference']=float(np.max(np.abs(mean-recomputed)))
        loss=pinfo['models'][name]['config']['loss']
        array(out/(name+'_train_mean.npy'),mean)
        for split in SPLITS:
            a,rows=loaded[name,split]
            assert np.array_equal(a['baseline.npy'],np.broadcast_to(mean,a['baseline.npy'].shape))
            assert np.array_equal(a['teachers.npy'],a['raw_teachers.npy'])
            extra={}
            for group,file in [('projection','predictions.npy'),('baseline','baseline.npy')]:
                p,t=a[file],a['teachers.npy']
                extra[group]=embedding_extra(p,t,mean,loss)
                array(out/(name+'_'+split+'_'+group+'_mean.npy'),p.astype(np.float64).mean(0))
                centered,_=centered_cosines(p,t,mean)
                table(out/(name+'_'+split+'_'+group+'_samples.csv'),[
                    {'pair_id':r['pair_id'],'image_key':r['image_key'],'audio_key':r['audio_key'],
                     'l2':float(np.linalg.norm(p[i].astype(np.float64)-t[i])),
                     'centered_cosine':float(centered[i]) if np.isfinite(centered[i]) else None,
                     'distance_to_train_mean':float(np.linalg.norm(p[i].astype(np.float64)-mean))}
                    for i,r in enumerate(rows)])
            q=read(root/(name+'_'+split+'_rvq')/'metrics.json')
            original=read(root/(name+'_'+split)/'metrics.json')
            extra.update(rvq=q,retrieval=original['retrieval'],baseline_retrieval=original['baseline_retrieval'])
            for group in ('projection','baseline'):
                source_group='projection' if group=='projection' else 'train_mean_baseline'
                assert abs(extra[group]['mse']-original[source_group]['mse'])<1e-12
                assert abs(extra[group]['cosine']-original[source_group]['cosine'])<1e-12
            summary[name][split]=extra
            comparison.append({'model':name,'split':split,**{k:extra['projection'][k] for k in (
                'total_loss','mse','cosine','norm_rmse','variance_ratio','predicted_variance_mean','teacher_variance_mean')},
                'l2':extra['projection']['l2']['mean'],
                'predicted_norm':extra['projection']['predicted_norm']['mean'],
                'teacher_norm':extra['projection']['teacher_norm']['mean'],
                'centered_cosine':extra['projection']['centered_cosine']['distribution'].get('mean'),
                'baseline_loss':extra['baseline']['total_loss'],'baseline_cosine':extra['baseline']['cosine'],
                'cosine_gain':extra['projection']['cosine']-extra['baseline']['cosine'],
                'rvq_first_6':q['predicted']['match_rate_first_6'],'rvq_12':q['predicted']['match_rate_12']})
        old=TRAIN/(name+'_val')
        new=root/(name+'_val')
        rvq_old=TRAIN/(name+'_val_rvq');rvq_new=root/(name+'_val_rvq')
        delta={f:float(np.max(np.abs(np.load(new/f,allow_pickle=False)-np.load(old/f,allow_pickle=False))))
               for f in ('predictions.npy','teachers.npy','baseline.npy')}
        if any(v>1e-6 for v in delta.values()):
            raise ValueError('Validation embeddings differ from prior evaluation')
        token_equal={f:bool(np.array_equal(np.load(rvq_new/f,allow_pickle=False),np.load(rvq_old/f,allow_pickle=False)))
                     for f in ('predicted_tokens.npy','teacher_tokens.npy','baseline_tokens.npy')}
        assert all(token_equal.values())
        reproduced[name]={'max_abs_array_difference':delta,'rvq_arrays_equal':token_equal,
                          'metrics_equal':read(new/'metrics.json')==read(old/'metrics.json'),
                          'rvq_metrics_equal':read(rvq_new/'metrics.json')==read(rvq_old/'metrics.json')}
        logs=samples(TRAIN/name/'history.csv')
        epoch=pinfo['models'][name]['epoch']
        for label,row in [('best_epoch',next(r for r in logs if int(r['epoch'])==epoch)),('last_epoch',logs[-1])]:
            history.append({'model':name,'source':label,'epoch':int(row['epoch']),
                'logged_train_loss':float(row['train_loss']),'logged_train_cosine':float(row['train_cosine_similarity']),
                'logged_val_loss':float(row['val_loss']),'logged_val_cosine':float(row['val_cosine_similarity']),
                'fixed_best_eval_train_loss':summary[name]['train']['projection']['total_loss'],
                'fixed_best_eval_train_cosine':summary[name]['train']['projection']['cosine']})
    # Check both encoders use the same teachers, pair order, and Train mean.
    for split in SPLITS:
        a,r=loaded['P-A1',split];b,s=loaded['P-A2',split]
        assert [v['pair_id'] for v in r]==[v['pair_id'] for v in s]
        for file in ('teachers.npy','baseline.npy'):
            assert np.array_equal(a[file],b[file])
    # One combined gallery, Train entries first, duplicates merged by target key.
    gallery=[];keys=[];seen=set();gallery_rows=[]
    for split in SPLITS:
        a,rows=loaded['P-A1',split]
        for i,row in enumerate(rows):
            key=row['audio_key']
            if key not in seen:
                seen.add(key);keys.append(key);gallery.append(a['teachers.npy'][i])
                gallery_rows.append({'index':len(keys)-1,'audio_key':key,'audio_id':row['audio_id'],'source_split':split})
    gallery=np.stack(gallery)
    table(out/'common_gallery.csv',gallery_rows)
    common={}
    for name in MODELS:
        common[name]={}
        for split in SPLITS:
            a,rows=loaded[name,split];common[name][split]={}
            for group,file in [('projection','predictions.npy'),('baseline','baseline.npy')]:
                metrics,details=shared_retrieval(a[file],rows,gallery,keys)
                common[name][split][group]=metrics
                table(out/(name+'_'+split+'_'+group+'_common_gallery_queries.csv'),details)
    save(out/'common_retrieval.json',common)
    # Same 20 fixed 1000-pair Train subsets for both encoders; Val is the fixed1000.
    indices=np.stack([np.random.default_rng(42+i).choice(SPLITS['train'],1000,replace=False) for i in range(20)])
    array(out/'balanced_train_indices.npy',indices.astype(np.int32))
    table(out/'balanced_train_pair_ids.csv',[{'repeat':j,'pair_id':loaded['P-A1','train'][1][i]['pair_id']}
          for j,subset in enumerate(indices) for i in subset])
    balanced=[];token_summary=[]
    for name in MODELS:
        for split in SPLITS:
            src=root/(name+'_'+split+'_rvq')
            for group in ('predicted','teacher','baseline'):
                token=np.load(src/(group+'_tokens.npy'),allow_pickle=False)
                allstats=balanced_token_stats(token)
                for d in allstats:
                    token_summary.append({'model':name,'split':split,'group':group,'count':len(token),
                        'unique_sequences_first_6':len(np.unique(token[:,:6],axis=0)),
                        'unique_sequences_12':len(np.unique(token,axis=0)),**d})
                subsets=indices if split=='train' else [np.arange(len(token))]
                for repeat,subset in enumerate(subsets):
                    tok=token[subset]
                    for d in balanced_token_stats(tok):
                        balanced.append({'model':name,'split':split,'group':group,'repeat':repeat,'count':len(tok),
                            'unique_sequences_first_6':len(np.unique(tok[:,:6],axis=0)),**d})
    table(out/'comparison.csv',comparison)
    table(out/'training_log_comparison.csv',history)
    table(out/'full_token_statistics.csv',token_summary)
    table(out/'balanced_token_statistics.csv',balanced)
    save(out/'summary.json',summary)
    save(out/'validation_reproduction.json',reproduced)
    save(out/'analysis_policy.json',{'embedding_weighting':'pair-weighted, same as training/previous evaluation',
        'retrieval_weighting':'unique image content; gallery unique Audio target key; all observed positives',
        'common_gallery_size':len(keys),'gallery_order':'first observed Train targets then Validation targets',
        'balanced_tokens':'20 Train subsets, n=1000 without replacement, RNG seeds42..61; same indices across encoders; fixed1000 Val',
        'balanced_warning':'p05/p95 across subsamples describe size sensitivity, not independent-run confidence intervals',
        'center_epsilon_absolute':CENTER_EPS,'centered_baseline':'zero vector, hence all undefined/excluded',
        'test_features_read':0})
    print('Analysis complete; common gallery',len(keys),'targets; Validation reproduction',reproduced,flush=True)


def plots(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/'plots';out.mkdir(exist_ok=False)
    summary=read(root/'analysis/summary.json')
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for j,name in enumerate(MODELS):
        for split,color in [('train','tab:blue'),('val','tab:orange')]:
            a=checked_arrays(root/(name+'_'+split),read(root/(name+'_'+split)/'evaluation.json'))
            p,t=a['predictions.npy'],a['teachers.npy']
            axes[j,0].hist(np.linalg.norm(p,axis=1),bins=45,density=True,histtype='step',color=color,label=split+' prediction')
            axes[j,0].hist(np.linalg.norm(t,axis=1),bins=45,density=True,histtype='step',linestyle='--',color=color,label=split+' teacher')
            centered,_=centered_cosines(p,t,a['baseline.npy'][0])
            axes[j,1].hist(centered[np.isfinite(centered)],bins=45,density=True,histtype='step',color=color,label=split)
            q=summary[name][split]['rvq']['predicted']['per_level_match_rate']
            axes[j,2].plot(range(1,13),q,marker='o',color=color,label=split)
        for ax,label in zip(axes[j],('Embedding norm','Centered cosine','RVQ level (1-based)')):
            ax.set_xlabel(label);ax.set_title(name);ax.legend(fontsize=8);ax.grid(alpha=.2)
        axes[j,2].set_ylabel('Position agreement')
    fig.tight_layout()
    for suffix in ('png','svg'):
        fig.savefig(out/('train_val.'+suffix),dpi=150)
    plt.close(fig)
    token=samples(root/'analysis/full_token_statistics.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,name in zip(axes,MODELS):
        for split in SPLITS:
            for group in ('predicted','teacher'):
                rows=[r for r in token if r['model']==name and r['split']==split and r['group']==group]
                ax.plot([int(r['level']) for r in rows],[float(r['entropy_bits']) for r in rows],marker='o',
                        linestyle='-' if group=='predicted' else '--',label=split+' '+group)
        ax.set(xlabel='RVQ level',ylabel='Entropy (bits)',title=name);ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout()
    for suffix in ('png','svg'):
        fig.savefig(out/('token_entropy.'+suffix),dpi=150)
    plt.close(fig)


def audit(root):
    before=read(root/'inputs_before.json')
    after=snapshot(before)
    changes=[p for p,v in before.items() if after[p]!=v]
    save(root/'input_integrity_after.json',{'files':len(before),'content_hash_checked':sum('sha256' in v for v in before.values()),
        'changed':changes,'test_features_read':0,'cache_protection':'all file size/mtime; only used Train/Val arrays content-read'})
    if changes:
        raise ValueError('Protected inputs changed')
    print('No changes in',len(before),'protected inputs',flush=True)


def run(root):
    if root.exists():
        raise ValueError('Existing outputs cannot be overwritten')
    executables={'projection':REPO.parent/'.venv-projection/bin/python','mrt':REPO.parent/'.venv/bin/python',
                 'plot':REPO.parent/'.venv-diagnostics-plot/bin/python'}
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OMP_NUM_THREADS':'4',
         'WANDB_MODE':'disabled','PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':'/tmp/mrt2-diagnostics-matplotlib'}
    phases=[('prepare','projection',[])]+[(f'{name}_{split}','projection',['--model',name,'--split',split])
        for name in MODELS for split in SPLITS]+[('rvq','mrt',[]),('analyze','projection',[]),('plots','plot',[]),('audit','projection',[])]
    records=[]
    for name,interpreter,extra in phases:
        phase='evaluate' if extra else name
        cmd=[str(executables[interpreter]),'-B',str(Path(__file__).resolve()),phase,'--root',str(root),*extra]
        print('START',name,flush=True);start=time.perf_counter()
        with tempfile.TemporaryFile(mode='w+') as f:
            result=subprocess.run(cmd,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT)
            f.seek(0);log=f.read()
        print(log,flush=True)
        record={'name':name,'command':cmd,'cwd':str(REPO),'seconds':time.perf_counter()-start,
                'returncode':result.returncode,'environment':{k:env[k] for k in (
                    'CUDA_VISIBLE_DEVICES','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','WANDB_MODE')}}
        if root.exists():
            folder=root/'stages';folder.mkdir(exist_ok=True)
            save(folder/(name+'.json'),record)
            with (folder/(name+'.log')).open('x') as f:
                f.write(log)
        records.append(record)
        if result.returncode:
            raise SystemExit(f'Failed: {name}; failed outputs retained; no overwrite/retry')
    save(root/'execution.json',{'status':'complete','stages':records,'additional_training':False,'test_features_read':0})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('run','prepare','evaluate','rvq','analyze','plots','audit'))
    p.add_argument('--root',type=Path,default=Path('outputs/projection/art2mus_train_eval_01'))
    p.add_argument('--model',choices=list(MODELS))
    p.add_argument('--split',choices=list(SPLITS))
    args=p.parse_args();root=args.root.resolve()
    if args.phase=='evaluate':
        if not args.model or not args.split:
            p.error('evaluate requires --model and --split')
        evaluate(root,args.model,args.split)
    else:
        globals()[args.phase](root)


if __name__=='__main__':
    main()
