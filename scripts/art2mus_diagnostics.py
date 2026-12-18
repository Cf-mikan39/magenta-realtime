"""AGENTS10: fixed-Train memorization and cached-window diagnostics.

Separate phases keep PyTorch and LiteRT in their original environments. Existing
inputs are read-only; every output is exclusive-create. Test arrays are never read.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.art2mus_postval import (CACHES, CSV, CSV_SHA, TRAIN, array,
                                     digest, read, save, table)

SEED = 42
LOSS = {"mse_weight": 1., "cosine_weight": .1, "norm_weight": 0.}


def describe(values):
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"count": 0}
    return {"count": len(v), "mean": float(v.mean()), "median": float(np.median(v)),
            "std_ddof_0": float(v.std()), "min": float(v.min()), "max": float(v.max()),
            **{f"p{q:02}": float(np.percentile(v, q)) for q in (1, 5, 25, 75, 95, 99)}}


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if np.any(denominator <= 1e-20):
        raise ValueError("Undefined cosine")
    return np.clip(np.sum(a*b, axis=-1)/denominator, -1, 1)


def window_statistics(windows, mean):
    w, m = np.asarray(windows, np.float64), np.asarray(mean, np.float64)
    if w.ndim != 2 or w.shape[1] != 768 or len(w) not in (1, 2, 3):
        raise ValueError("Unexpected cached window shape")
    norms = np.linalg.norm(w, axis=1)
    mean_norm = float(np.linalg.norm(m))
    row = {"window_count": len(w), "mean_norm": mean_norm,
           "window_norm_mean": float(norms.mean()),
           "norm_shrink": float(norms.mean()-mean_norm),
           "norm_shrink_fraction": float(1-mean_norm/norms.mean()),
           "within_msd": float(np.mean(np.sum((w-m)**2, axis=1)))}
    cs = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        valid = j < len(w)
        row[f"cosine_{i+1}{j+1}"] = float(cosine(w[i], w[j])) if valid else None
        row[f"l2_{i+1}{j+1}"] = float(np.linalg.norm(w[i]-w[j])) if valid else None
        if valid:
            cs.append(row[f"cosine_{i+1}{j+1}"])
    row["pairwise_cosine_mean"] = float(np.mean(cs)) if cs else None
    for i in range(3):
        row[f"z{i+1}_norm"] = float(norms[i]) if i < len(w) else None
        row[f"z{i+1}_mean_cosine"] = float(cosine(w[i], m)) if i < len(w) else None
        row[f"z{i+1}_mean_l2"] = float(np.linalg.norm(w[i]-m)) if i < len(w) else None
    row["window_mean_cosine"] = float(np.mean(cosine(w, m)))
    # Exact variance identity separates amplitude change from direction/cancellation.
    row["variance_identity_error"] = float(abs(np.mean(norms**2)-mean_norm**2-row["within_msd"]))
    return row


def select_pairs(image, audio, count=64, seed=SEED):
    candidates = sorted((p for p in image.pairs if p.split == "train"), key=lambda p:p.pair_id)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(candidates))
    seen_image, seen_audio, selected = set(), set(), []
    for i in order:
        p = candidates[i]
        ik = image.manifest["refs"][p.pair_id]["key"]
        ak = audio.target_key(p.pair_id)
        entry = audio.manifest["entries"][audio.manifest["refs"][p.pair_id]["key"]]
        # Three windows containing >=9.9s real audio each, avoiding severe padding.
        complete = entry["windows_shape"][0] == 3 and all(
            w["end_seconds"]-w["start_seconds"] >= 9.9 for w in entry["window_intervals"])
        if complete and ik not in seen_image and ak not in seen_audio:
            selected.append(p)
            seen_image.add(ik)
            seen_audio.add(ak)
        if len(selected) == count:
            return selected
    raise ValueError("Not enough distinct three-window Train pairs")


def checked_arrays(root, metadata):
    result = {}
    for name, checksum in metadata["array_sha256"].items():
        path = root/name
        if digest(path) != checksum:
            raise ValueError(f"Diagnostic array changed: {path}")
        result[name] = np.load(path, allow_pickle=False)
    return result


def snapshot(paths):
    result = {}
    for name, old in paths.items():
        path = Path(name)
        stat = path.stat()
        value = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if "sha256" in old:
            value["sha256"] = digest(path)
        result[str(path)] = value
    return result


def prepare(root):
    from projection.cache import paired_caches
    if digest(CSV) != CSV_SHA:
        raise ValueError("Fixed CSV changed")
    root.mkdir(parents=True, exist_ok=False)
    old = read(REPO/'outputs/projection/art2mus_postval_01/reports/inputs_before.json')
    for path in (REPO/'outputs/projection/art2mus_postval_01').rglob('*'):
        if path.is_file():
            old[str(path)] = {"sha256": "capture"} if path.suffix not in ('.wav', '.npy') else {}
    for path in (REPO/'projection').glob('*.py'):
        old[str(path)] = {"sha256": "capture"}
    save(root/'inputs_before.json', snapshot(old))
    clip, audio = paired_caches(CACHES/'clip_cache', CACHES/'audio_cache')
    ib, _ = paired_caches(CACHES/'imagebind_cache', CACHES/'audio_cache')
    pairs = select_pairs(clip, audio)
    records = []
    for p in pairs:
        records.append({**asdict(p), "image_key": clip.manifest['refs'][p.pair_id]['key'],
                        "audio_key": audio.target_key(p.pair_id),
                        "audio_entry_key": audio.manifest['refs'][p.pair_id]['key']})
    save(root/'selection.json', {
        "seed": SEED, "split": "train", "count": len(pairs), "pairs": records,
        "method": "Lexicographic pair_id sort; numpy default_rng(42) permutation; greedy unique image SHA/audio target; three windows each >=9.9s real audio",
        "test_features_read": 0})
    table(root/'selected_pairs.csv', records)
    target = np.stack([audio.audio(p.pair_id) for p in pairs])
    files = {'teachers.npy': target,
             'clip.npy': np.stack([clip.image(p.pair_id) for p in pairs]),
             'imagebind.npy': np.stack([ib.image(p.pair_id) for p in pairs])}
    for name, values in files.items():
        array(root/name, values)
    save(root/'provenance.json', {
        "csv": str(CSV), "csv_sha256": digest(CSV), "pairs_fingerprint": audio.manifest['pairs_fingerprint'],
        "cache_ids": {n:c.manifest['fingerprint'] for n,c in [('clip',clip),('imagebind',ib),('audio',audio)]},
        "cache_dirs": {n:str(c.root) for n,c in [('clip',clip),('imagebind',ib),('audio',audio)]},
        "audio_contract": audio.manifest['contract'],
        "image_contracts": {'clip':clip.manifest['contract'], 'imagebind':ib.manifest['contract']},
        "array_sha256": {n:digest(root/n) for n in files},
        "source_sha256": {str(p.relative_to(REPO)):digest(p) for p in
                          [Path(__file__), REPO/'projection/model.py',REPO/'projection/training.py', REPO/'projection/cache.py']},
        "tracking": "disabled; no WandB import or network submission"})
    print('Selected 64 distinct Train pairs; original inputs captured', flush=True)


def embedding_summary(p, t):
    from projection.evaluation import embedding_metrics, retrieval
    rows, metrics = embedding_metrics(p, t)
    metrics.update(l2=describe(np.linalg.norm(p.astype(np.float64)-t, axis=1)),
                   teacher_variance=float(np.var(t.astype(np.float64), axis=0).mean()),
                   predicted_norm_distribution=describe(np.linalg.norm(p, axis=1)),
                   teacher_norm_distribution=describe(np.linalg.norm(t, axis=1)),
                   cosine_distribution=describe(cosine(p, t)))
    metrics['variance_ratio'] = metrics['output_mean_variance']/metrics['teacher_variance']
    metrics['retrieval'] = retrieval(p,t,list(range(len(t))),list(range(len(t))))
    return rows, metrics


def overfit(root, encoder, lr=1e-4, epochs=500):
    import torch
    from projection.model import ProjectionMLP, loss_terms
    from projection.training import rng_state
    settings = {'encoder':encoder, 'seed':SEED, 'epochs':epochs, 'batch_size':64,
                'learning_rate':lr, 'optimizer':'AdamW', 'weight_decay':0., 'dropout':0.,
                'hidden_dim':1024, 'activation':'gelu', 'target_normalization':'raw',
                'training_output_normalization':'none', 'loss':LOSS, 'device':'cpu',
                'num_threads':4, 'initialization':'fresh; torch default', 'wandb':'disabled',
                'evaluation_split':'same 64 Train pairs; no Validation or early stopping'}
    name = f'{encoder}_lr{lr:g}'
    out = root/'overfit'/name
    out.mkdir(parents=True,exist_ok=False)
    save(out/'config.json', settings)
    data = checked_arrays(root,read(root/'provenance.json'))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    x, y = torch.from_numpy(data[encoder+'.npy'].copy()), torch.from_numpy(data['teachers.npy'].copy())
    assert len(x) == len(y) == 64
    model_config = {'input_dim':x.shape[1], 'hidden_dim':1024,'dropout':0.,'activation':'gelu'}
    model = ProjectionMLP(**model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.)
    generator = torch.Generator().manual_seed(SEED)
    initial = {k:v.detach().clone() for k,v in model.state_dict().items()}
    history, diagnostics = [], []
    start = time.perf_counter()
    for epoch in range(epochs+1):
        if epoch:
            model.train()
            indices = torch.randperm(len(x),generator=generator)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_terms(model(x[indices]),y[indices],LOSS)[0].mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            if epoch in (1, 10, 100, epochs):
                diagnostics.append({'epoch':epoch, 'parameters':[
                    {'name':n,'gradient_l2':float(p.grad.norm()),
                     'gradient_finite':bool(torch.isfinite(p.grad).all())}
                    for n,p in model.named_parameters()]})
            optimizer.step()
        model.eval()
        with torch.no_grad():
            p = model(x)
            terms = loss_terms(p,y,LOSS)
            row = {'epoch':epoch,'loss':float(terms[0].mean()),'mse':float(terms[1].mean()),
                   'cosine':float(1-terms[2].mean()), 'predicted_norm':float(p.norm(dim=1).mean()),
                   'teacher_norm':float(y.norm(dim=1).mean()),
                   'predicted_variance':float(p.var(dim=0,unbiased=False).mean()),
                   'l2':float((p-y).norm(dim=1).mean())}
            history.append(row)
        if epoch % 100 == 0:
            print(name, row, flush=True)
    p = p.numpy().astype(np.float32)
    target = y.numpy()
    rows, metrics = embedding_summary(p,target)
    metrics.update(final_epoch=epochs, seconds=time.perf_counter()-start,
                   first_epoch_mean_cosine_ge_095=next((r['epoch'] for r in history if r['cosine']>=.95),None),
                   first_epoch_mean_cosine_ge_099=next((r['epoch'] for r in history if r['cosine']>=.99),None),
                   loss=history[-1]['loss'])
    table(out/'history.csv',history)
    table(out/'samples.csv',[{'pair_id':s['pair_id'],**r} for s,r in zip(read(root/'selection.json')['pairs'],rows)])
    dimensions=[]
    for group,v in [('predicted',p),('teacher',target)]:
        for i,(mu,var) in enumerate(zip(v.astype(np.float64).mean(0),v.astype(np.float64).var(0))):
            dimensions.append({'group':group,'dimension':i,'mean':float(mu),'variance_ddof_0':float(var)})
    table(out/'dimension_stats.csv',dimensions)
    array(out/'predictions.npy',p)
    save(out/'metrics.json',metrics)
    save(out/'gradient_update_checks.json',{'gradient_snapshots':diagnostics,
        'parameter_changes':[{'name':n,'delta_l2':float((v-initial[n]).norm()),
                              'finite':bool(torch.isfinite(v).all())} for n,v in model.state_dict().items()],
        'matching':'Selection pairs index every image and raw mean teacher through the same pair_id; checksums verified',
        'teacher_recomputed':False,'normalization':'none','optimizer_updates':epochs})
    checkpoint = {'schema_version':1,'output_space':'musiccoca_audio','kind':'diagnostic_overfit',
                  'diagnostic_only':True, 'model_config':model_config,'settings':settings,
                  'selection_sha256':digest(root/'selection.json'),'epoch':epochs,
                  'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':rng_state('cpu'),
                  'shuffle_generator_state':generator.get_state()}
    with (out/'checkpoint.pt').open('xb') as f:
        torch.save(checkpoint,f)
    save(out/'artifacts.json',{'checkpoint_sha256':digest(out/'checkpoint.pt'),
         'predictions_sha256':digest(out/'predictions.npy'), 'torch_version':str(torch.__version__),
         'numpy_version':np.__version__, 'selection_sha256':digest(root/'selection.json')})


def numeric_summary(rows, masks):
    excluded = {'audio_key','audio_id','audio_path','pair_ids','image_ids','image_paths','split',
                'source_sha256','window_intervals','padded_windows'}
    result = {}
    for group,mask in masks.items():
        selected = [r for r,v in zip(rows,mask) if v]
        result[group] = {'audio_targets':len(selected), 'pairs':sum(r['pair_count'] for r in selected),
                         'statistics':{k:describe([r[k] for r in selected if r[k] is not None])
                            for k in rows[0] if k not in excluded and isinstance(rows[0][k],(int,float,type(None)))}}
    return result


def strata(rows):
    n = np.array([r['window_count'] for r in rows])
    padding = np.array([r['padding_seconds_total'] for r in rows])
    return {'all':np.ones(len(rows),bool),'three_windows':n==3,'at_most_two_windows':n<=2,
            'padded':padding>1/16000,'unpadded':padding<=1/16000,
            'tail_padding_ge_0_5s':padding>=.5,'three_windows_small_padding':(n==3)&(padding<.05)}


def cross_track_indices(count, seed=SEED):
    if count < 2:
        raise ValueError('Need two distinct audio targets')
    order = np.random.default_rng(seed).permutation(count)
    return order, np.roll(order,1)


def windows(root):
    from projection.cache import Cache
    audio = Cache(CACHES/'audio_cache','audio')
    for split in ('train','val'):
        out = root/'windows'/split
        out.mkdir(parents=True,exist_ok=False)
        groups = {}
        for p in audio.pairs:
            if p.split == split:
                groups.setdefault(audio.manifest['refs'][p.pair_id]['key'],[]).append(p)
        rows, values, present = [], [], []
        for key,pairs in sorted(groups.items()):
            entry = audio.manifest['entries'][key]
            w = audio.array(entry['windows'],entry['sha256']['windows'],entry['windows_shape'])
            m = audio.audio(pairs[0].pair_id)
            if not np.array_equal(w.mean(0),m):
                raise ValueError('Raw mean/window mismatch')
            stats = window_statistics(w,m)
            intervals = entry['window_intervals']
            padding = [max(0.,10-(i['end_seconds']-i['start_seconds'])) for i in intervals]
            row = {'audio_key':key,'split':split,'audio_id':pairs[0].audio_id,
                   'audio_path':pairs[0].audio_path,'source_sha256':entry['source_sha256'],
                   'pair_ids':[p.pair_id for p in pairs],'image_ids':[p.image_id for p in pairs],
                   'image_paths':[p.image_path for p in pairs],'pair_count':len(pairs),
                   'window_intervals':intervals,'padded_windows':[p>1/16000 for p in padding],
                   'padding_seconds_total':sum(padding), **stats}
            rows.append(row)
            packed = np.zeros((4,768),np.float32)
            packed[:len(w)] = w
            packed[3] = m
            values.append(packed)
            present.append([i<len(w) or i==3 for i in range(4)])
        values, present = np.stack(values), np.array(present,bool)
        table(out/'audio_targets.csv',rows)
        save(out/'audio_targets.json',rows)
        array(out/'embeddings.npy',values)
        array(out/'present.npy',present)
        masks = strata(rows)
        summary = numeric_summary(rows,masks)
        # Exactly one different-target cyclic partner per unique target, per stratum.
        cross_rows, feature_stats = [], []
        for group,mask in masks.items():
            indices = np.flatnonzero(mask)
            if len(indices)>=2:
                a,b = cross_track_indices(len(indices))
                a,b = indices[a],indices[b]
                for condition,ci in [('z1',0),('mean',3)]:
                    c = cosine(values[a,ci],values[b,ci])
                    l2 = np.linalg.norm(values[a,ci].astype(np.float64)-values[b,ci],axis=1)
                    summary[group][f'between_track_{condition}_cosine'] = describe(c)
                    summary[group][f'between_track_{condition}_l2'] = describe(l2)
                    cross_rows.extend({'stratum':group,'condition':condition,
                        'audio_key_a':rows[i]['audio_key'],'audio_key_b':rows[j]['audio_key'],
                        'cosine':float(cc),'l2':float(ll)} for i,j,cc,ll in zip(a,b,c,l2))
            if not len(indices):
                continue
            for ci,condition in enumerate(('z1','z2','z3','mean')):
                use=mask & present[:,ci]
                if not np.any(use):
                    continue
                v=values[use,ci].astype(np.float64)
                feature_stats.append({'stratum':group,'condition':condition,'count':len(v),
                    'norm_mean':float(np.linalg.norm(v,axis=1).mean()),
                    'dimension_variance_mean':float(v.var(0).mean()),
                    'population_mean_norm':float(np.linalg.norm(v.mean(0)))})
            if len(indices)>1:
                shrink=np.array([rows[i]['norm_shrink'] for i in indices])
                within=np.array([rows[i]['within_msd'] for i in indices])
                summary[group]['pearson_within_msd_vs_norm_shrink']=float(np.corrcoef(within,shrink)[0,1])
        table(out/'between_tracks.csv',cross_rows)
        table(out/'feature_stats.csv',feature_stats)
        save(out/'summary.json',summary)
        save(out/'artifacts.json',{'array_sha256':{n:digest(out/n) for n in ('embeddings.npy','present.npy')},
            'audio_targets_sha256':digest(out/'audio_targets.json'),
            'cache_id':audio.manifest['fingerprint'],'split':split,'test_arrays_read':0,
            'missing_z3':'zero placeholder guarded by present.npy; never included in statistics/RVQ',
            'padding':'inferred from interval duration; less than one 16kHz sample ignored; zero-padded tail has equal pooling weight',
            'cross_track_sampling':'seed42 permutation, pair each target with previous cyclic item; no self-pairs; not all-pairs estimator',
            'unit':'unique cached audio entry key (source SHA/start/duration); identical embedding values not merged'})
        print(split,len(rows),'unique Audio targets',sum(r['pair_count'] for r in rows),'pairs',flush=True)


def token_metrics(a,b):
    a,b=np.asarray(a),np.asarray(b)
    eq=a==b
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=12 or not len(a):
        raise ValueError('Bad RVQ comparison')
    return {'match_rate_12':float(eq.mean()),'match_rate_first_6':float(eq[:,:6].mean()),
            'per_level_match_rate':eq.mean(0).tolist(),
            'whole_sequence_12':float(eq.all(1).mean()),
            'whole_sequence_first_6':float(eq[:,:6].all(1).mean()),'count':len(a)}


def token_distribution(tokens,group):
    rows=[]
    for level in range(12):
        hist=Counter(int(v) for v in tokens[:,level])
        probs=np.array(list(hist.values()),np.float64)/len(tokens)
        rows.append({'group':group,'level_1based':level+1,'count':len(tokens),
            'unique_tokens':len(hist),'entropy_bits':float(-np.sum(probs*np.log2(probs))),
            'top_token_fraction':float(probs.max()),'histogram':dict(sorted(hist.items())),
            'unique_sequences_first_6':len(np.unique(tokens[:,:6],axis=0)),
            'unique_sequences_12':len(np.unique(tokens,axis=0))})
    return rows


def rvq(root):
    from magenta_rt import musiccoca, paths
    provenance=read(root/'provenance.json')
    resources=Path(paths.musiccoca_dir()).resolve()
    checksum=digest(resources/'pretrained_vector_quantizer.tflite')
    expected=[a['sha256'] for a in provenance['audio_contract']['assets'] if a['name']=='pretrained_vector_quantizer.tflite']
    if expected!=[checksum]:
        raise ValueError('Teacher/RVQ asset mismatch')
    model=musiccoca.MusicCoCa(resource_dir=resources)
    out=root/'rvq'
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    def tokenize(v):
        v=np.asarray(v,np.float32)
        if v.ndim!=2 or v.shape[1]!=768 or not np.isfinite(v).all():
            raise ValueError('Invalid input embedding')
        result=np.asarray(model.tokenize(v),np.int32)
        if result.shape!=(len(v),12) or np.any(result<0) or np.any(result>=1024):
            raise ValueError('Invalid tokens')
        return result
    teacher=checked_arrays(root,provenance)['teachers.npy']
    teacher_tokens=tokenize(teacher)
    array(out/'overfit_teacher_tokens.npy',teacher_tokens)
    a_metrics,dist={},token_distribution(teacher_tokens,'teacher64')
    for run in sorted((root/'overfit').iterdir()):
        info=read(run/'artifacts.json')
        if digest(run/'predictions.npy')!=info['predictions_sha256']:
            raise ValueError('Overfit predictions changed')
        tokens=tokenize(np.load(run/'predictions.npy',allow_pickle=False))
        array(out/(run.name+'_tokens.npy'),tokens)
        a_metrics[run.name]=token_metrics(tokens,teacher_tokens)
        dist.extend(token_distribution(tokens,run.name))
    save(out/'overfit_metrics.json',a_metrics)
    table(out/'overfit_distributions.csv',dist)
    for split in ('train','val'):
        src=root/'windows'/split
        target=out/split
        target.mkdir(exist_ok=False)
        info=read(src/'artifacts.json')
        values=checked_arrays(src,info)
        if digest(src/'audio_targets.json')!=info['audio_targets_sha256']:
            raise ValueError('Window sample metadata changed')
        v,present=values['embeddings.npy'],values['present.npy']
        tokens=np.full((len(v),4,12),-1,np.int32)
        for ci,condition in enumerate(('z1','z2','z3','mean')):
            for i in range(0,len(v),512):
                indices=np.flatnonzero(present[i:i+512,ci])+i
                if len(indices):
                    tokens[indices,ci]=tokenize(v[indices,ci])
            print('RVQ',split,condition,int(present[:,ci].sum()),flush=True)
        array(target/'tokens.npy',tokens)
        rows=read(src/'audio_targets.json')
        metrics,distributions={},[]
        for group,mask in strata(rows).items():
            if not np.any(mask):
                continue
            metrics[group]={}
            for ci,condition in enumerate(('z1','z2','z3','mean')):
                use=mask & present[:,ci]
                if np.any(use):
                    distributions.extend(token_distribution(tokens[use,ci],group+'/'+condition))
            for i,j in ((0,1),(1,2),(0,2),(0,3),(1,3),(2,3)):
                use=mask&present[:,i]&present[:,j]
                if np.any(use):
                    metrics[group][f'{i+1}-{j+1}']=token_metrics(tokens[use,i],tokens[use,j])
        comparisons=[]
        for row,token,valid in zip(rows,tokens,present):
            changes=[]
            comparison={'audio_key':row['audio_key'],'audio_id':row['audio_id']}
            for i in range(3):
                comparison[f'z{i+1}_tokens']=token[i].tolist() if valid[i] else None
                for k in (6,12):
                    comparison[f'z{i+1}_mean_match_{k}']=float(np.mean(token[i,:k]==token[3,:k])) if valid[i] else None
                if valid[i]:
                    changes.append(comparison[f'z{i+1}_mean_match_6'])
            comparison['mean_tokens']=token[3].tolist()
            comparison['window_mean_match_6']=float(np.mean(changes))
            comparisons.append(comparison)
        table(target/'comparisons.csv',comparisons)
        table(target/'distributions.csv',distributions)
        save(target/'metrics.json',metrics)
        # Repeated pairs are retained in metadata but never overweight unique-target statistics.
        n3=[i for i,r in enumerate(rows) if r['window_count']==3]
        criteria={'similar_windows':lambda i:-rows[i]['pairwise_cosine_mean'],
                  'dissimilar_windows':lambda i:rows[i]['pairwise_cosine_mean'],
                  'largest_token_change':lambda i:comparisons[i]['window_mean_match_6'],
                  'smallest_token_change':lambda i:-comparisons[i]['window_mean_match_6']}
        representatives=[]
        for category,key in criteria.items():
            for rank,i in enumerate(sorted(n3,key=lambda i:(key(i),rows[i]['audio_key']))[:3],1):
                representatives.append({'category':category,'rank':rank,**rows[i],**comparisons[i]})
        save(target/'representatives.json',representatives)
        table(target/'representatives.csv',representatives)
        # Link window variability and quantization change without treating IDs as distances.
        c=np.array([r['pairwise_cosine_mean'] for r in rows])
        match=np.array([r['window_mean_match_6'] for r in comparisons])
        save(target/'associations.json',{'pearson_window_cosine_vs_window_mean_token_match_6':
            float(np.corrcoef(c,match)[0,1]),'warning':'descriptive association, not a causal music-quality measure'})
    save(out/'provenance.json',{'quantizer_sha256':checksum,'resource_dir':str(resources),
        'normalization':'raw unchanged; no encoder/mapper inference or fine tuning',
        'seconds':time.perf_counter()-start,'numpy_version':np.__version__,
        'litert_version':importlib.metadata.version('ai-edge-litert'),'test_arrays_read':0})


def plots(root):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/'plots'
    out.mkdir(exist_ok=False)
    def finish(fig,name):
        fig.tight_layout()
        for extension in ('png','svg'):
            fig.savefig(out/f'{name}.{extension}',dpi=160)
        plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    for run in sorted((root/'overfit').iterdir()):
        with (run/'history.csv').open() as f:
            h=list(csv.DictReader(f))
        epochs=[int(r['epoch']) for r in h]
        for a,key in zip(ax.flat,('loss','mse','cosine','predicted_variance')):
            a.plot(epochs,[float(r[key]) for r in h],label=run.name)
            a.set(xlabel='Epoch',ylabel=key.replace('_',' '))
            a.grid(alpha=.2)
    ax[0,0].set_yscale('log')
    ax[0,1].set_yscale('log')
    ax[1,0].axhline(.95,color='gray',linestyle='--',linewidth=.8)
    ax[0,0].legend(fontsize=8)
    finish(fig,'overfit_curves')
    for split in ('train','val'):
        rows=read(root/'windows'/split/'audio_targets.json')
        n3=[r for r in rows if r['window_count']==3]
        fig,ax=plt.subplots(2,2,figsize=(11,8))
        within=[r[f'cosine_{i}{j}'] for r in n3 for i,j in ((1,2),(2,3),(1,3))]
        with (root/'windows'/split/'between_tracks.csv').open() as f:
            between=[float(r['cosine']) for r in csv.DictReader(f)
                     if r['stratum']=='three_windows' and r['condition']=='z1']
        ax[0,0].hist(within,bins=50,density=True,alpha=.6,label='within track (3 windows)')
        ax[0,0].hist(between,bins=50,density=True,alpha=.5,label='different track (Z1)')
        ax[0,0].set(xlabel='Cosine',ylabel='Density');ax[0,0].legend(fontsize=8)
        ax[0,1].hist([r['norm_shrink_fraction']*100 for r in n3],bins=50)
        ax[0,1].set(xlabel='Norm shrink (%)',ylabel='Audio targets')
        for i in range(1,4):
            ax[1,0].hist([r[f'z{i}_norm'] for r in n3],bins=50,histtype='step',label=f'Z{i}')
        ax[1,0].hist([r['mean_norm'] for r in n3],bins=50,histtype='step',label='mean')
        ax[1,0].set(xlabel='Embedding norm',ylabel='Audio targets');ax[1,0].legend()
        ax[1,1].hist([r['window_mean_cosine'] for r in n3],bins=50)
        ax[1,1].set(xlabel='Mean cosine(window, pooled teacher)',ylabel='Audio targets')
        fig.suptitle(f'{split}: unique Audio targets; three-window subset')
        finish(fig,split+'_window_distributions')
        with (root/'rvq'/split/'distributions.csv').open() as f:
            d=list(csv.DictReader(f))
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        for condition in ('z1','z2','z3','mean'):
            use=[r for r in d if r['group']=='three_windows/'+condition]
            for a,key in zip(ax,('entropy_bits','unique_tokens')):
                a.plot([int(r['level_1based']) for r in use],[float(r[key]) for r in use],marker='o',label=condition)
                a.set(xlabel='RVQ level (1-based)',ylabel=key.replace('_',' '));a.grid(alpha=.2)
        ax[0].legend()
        finish(fig,split+'_rvq_distributions')
        with (root/'rvq'/split/'comparisons.csv').open() as f:
            q=list(csv.DictReader(f))
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        ax[0].scatter([r['within_msd'] for r in rows],[r['norm_shrink'] for r in rows],s=3,alpha=.2)
        ax[0].set(xlabel='Within-track squared deviation',ylabel='Norm shrink (absolute)')
        ax[1].scatter([r['pairwise_cosine_mean'] for r in rows],
                      [float(r['window_mean_match_6']) for r in q],s=3,alpha=.2)
        ax[1].set(xlabel='Within-track cosine',ylabel='Mean RVQ first-6 agreement (window vs mean)')
        finish(fig,split+'_associations')
    save(out/'environment.json',{'matplotlib':matplotlib.__version__,'numpy':np.__version__})


def audit(root):
    before=read(root/'inputs_before.json')
    after=snapshot(before)
    changes=[name for name,value in before.items() if after[name]!=value]
    save(root/'input_integrity_after.json',{'files':len(before),
        'content_hash_checked':sum('sha256' in v for v in before.values()),
        'changed':changes, 'test_features_read':0,
        'cache_policy':'all cache files stat only in protection snapshot; only selected Train and Train/Val Audio features opened/checksummed'})
    if changes:
        raise ValueError(f'Original inputs changed: {changes[:5]}')
    print('Protected',len(before),'original files; changes=0',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','overfit','windows','rvq','plots','audit'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--encoder',choices=('clip','imagebind'))
    p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--epochs',type=int,default=500)
    args=p.parse_args()
    root=args.root.resolve()
    if args.phase=='overfit':
        if args.encoder is None or args.learning_rate<=0 or not 1<=args.epochs<=500:
            p.error('Overfit requires encoder, positive learning rate and 1..500 epochs')
        overfit(root,args.encoder,args.learning_rate,args.epochs)
    else:
        globals()[args.phase](root)


if __name__=='__main__':
    main()
