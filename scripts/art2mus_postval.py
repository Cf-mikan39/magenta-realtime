"""Independent, immutable-input Art2Mus scaling/RVQ/listening experiment.

prepare/select: Projection Python; rvq/generate: MRT2 Python. No training,
Test features, text encoding, mapper, Web UI, or original artifact writes.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
TRAIN = REPO / 'outputs/projection/art2mus_train_20261109_v1'
CACHES = REPO / 'outputs/projection/art2mus_20261109_v1/full'
CSV = REPO / 'outputs/projection/data_prep_20261109/prepared/art2mus/pairs.csv'
CSV_SHA = '6e2266bc1132713118a870060f26e5c9d711f16c71595084251b4c559a01dc8e'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write('\n')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda:file.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def array(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as file:
        np.save(file, values, allow_pickle=False)


def table(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def describe(values):
    values = np.asarray(values, np.float64)
    return {'mean':float(values.mean()), 'std_ddof_0':float(values.std()),
            'min':float(values.min()), 'max':float(values.max())}


def distance_metrics(predicted, target):
    p,t = np.asarray(predicted,np.float64),np.asarray(target,np.float64)
    pn,tn = np.linalg.norm(p,axis=1),np.linalg.norm(t,axis=1)
    if np.any(pn<=1e-12) or np.any(tn<=1e-12):
        raise ValueError('Zero norm feature')
    return {'l2':describe(np.linalg.norm(p-t,axis=1)),
            'mse':float(np.mean((p-t)**2)),
            'cosine':float(np.mean(np.clip(np.sum(p*t,axis=1)/(pn*tn),-1,1))),
            'norm':describe(pn), 'teacher_norm':describe(tn),
            'absolute_norm_error':float(np.mean(abs(pn-tn))),
            'norm_rmse':float(np.sqrt(np.mean((pn-tn)**2))),
            'dimension_variance_mean':float(p.var(0).mean())}


def scaling_constants(train_predictions, train_teachers):
    p,t = np.asarray(train_predictions,np.float64),np.asarray(train_teachers,np.float64)
    pn,tn = np.linalg.norm(p,axis=1),np.linalg.norm(t,axis=1)
    if len(p)!=len(t) or np.any(pn<=1e-12) or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('Invalid Train calibration arrays')
    return {'train_count':len(p), 'teacher_mean_norm':float(tn.mean()),
            'prediction_mean_norm':float(pn.mean()), 'A1_scale':float(tn.mean()/pn.mean()),
            'definition':'A1 = mean Train teacher norm / mean Train prediction norm; A2 = Train teacher mean norm / each prediction norm'}


def scaled(predictions, method, calibration):
    p = np.asarray(predictions,np.float32)
    if not np.isfinite(p).all() or np.any(np.linalg.norm(p,axis=1)<=1e-12):
        raise ValueError('Invalid prediction for positive scaling')
    if method=='A0':
        return p.copy()
    if method=='A1':
        return (p.astype(np.float64)*calibration['A1_scale']).astype(np.float32)
    if method=='A2':
        scale = calibration['teacher_mean_norm']/np.linalg.norm(p.astype(np.float64),axis=1)
        return (p.astype(np.float64)*scale[:,None]).astype(np.float32)
    raise ValueError('Unknown scaling method')


def ranking_check(raw, adjusted, teachers):
    # Use the same float32 Cosine ranking as projection.evaluation.retrieval.
    from projection.common import unit_rows
    gallery = unit_rows(teachers)
    a,b = unit_rows(raw),unit_rows(adjusted)
    changed_rows,changed_top5 = [],[]
    max_delta,minimum_changed_gap = 0.,None
    for i,(u,v) in enumerate(zip(a,b)):
        x,y = gallery@u,gallery@v
        first,second = np.argsort(-x,kind='stable'),np.argsort(-y,kind='stable')
        delta = float(np.max(abs(x-y)));max_delta=max(max_delta,delta)
        if not np.array_equal(first,second):
            changed_rows.append(i)
            ranks = np.flatnonzero(first!=second)
            gap = float(np.max(abs(x[first[ranks]]-x[second[ranks]])))
            minimum_changed_gap = gap if minimum_changed_gap is None else max(gap,minimum_changed_gap)
            if gap>4*delta+1e-6:
                raise ValueError('Rank change exceeds floating point tie tolerance')
        if not np.array_equal(first[:5],second[:5]):changed_top5.append(i)
    return {'changed_full_ranking_queries':len(changed_rows),'changed_top5_order_queries':len(changed_top5),
            'maximum_cosine_score_delta':max_delta,'maximum_original_score_gap_at_changed_positions':minimum_changed_gap,
            'interpretation':'positive scaling preserves mathematical ranks; changes must be float32 near ties'}


def protect_inputs(root):
    # Reuse the previous audit's file list; do not read Test feature contents.
    previous = read(TRAIN/'validation_analysis_v1/inputs_before.json')
    candidates = {Path(p):'sha256' in v for p,v in previous.items()}
    for name in ('P-A1_val','P-A2_val','P-A1_val_rvq','P-A2_val_rvq'):
        candidates.update({p:True for p in (TRAIN/name).rglob('*') if p.is_file()})
    result = {}
    for p,hashed in candidates.items():
        s=p.stat();entry={'size':s.st_size,'mtime_ns':s.st_mtime_ns}
        if hashed:entry['sha256']=digest(p)
        result[str(p)]=entry
    save(root/'reports/inputs_before.json',result)


def prepare(root):
    from projection.cache import paired_caches
    from projection.inference import ProjectionPredictor
    from projection.evaluation import embedding_metrics, retrieval
    import torch
    torch.set_num_threads(4)
    if digest(CSV)!=CSV_SHA:raise ValueError('Fixed CSV changed')
    protect_inputs(root)
    cases,teachers,baseline,first_samples=[],None,None,None
    for name,encoder in (('P-A1','clip'),('P-A2','imagebind')):
        source=TRAIN/(name+'_val');meta=read(source/'evaluation.json')
        if meta['split']!='val' or meta['effective_output_l2']:raise ValueError('Expected Raw Validation')
        predictor=ProjectionPredictor(TRAIN/name/'best.pt','cpu')
        if digest(TRAIN/name/'best.pt')!=meta['checkpoint_sha256']:raise ValueError('Checkpoint changed since Validation')
        image,audio=paired_caches(CACHES/(encoder+'_cache'),CACHES/'audio_cache')
        cp=predictor.checkpoint
        if cp['cache_ids']!={'image':image.manifest['fingerprint'],'audio':audio.manifest['fingerprint']}:
            raise ValueError('Caches changed since training')
        pairs=[p for p in image.pairs if p.split=='train']
        if len(pairs)!=7997:raise ValueError('Wrong Train split')
        train_p,train_t=[],[]
        for offset in range(0,len(pairs),64):
            batch=pairs[offset:offset+64]
            x=np.stack([image.image(p.pair_id) for p in batch])
            train_p.extend(predictor.predict_features(x,image.manifest['contract']))
            train_t.extend(audio.audio(p.pair_id) for p in batch)
        train_p,train_t=np.stack(train_p),np.stack(train_t)
        calibration=scaling_constants(train_p,train_t)
        calibration.update(checkpoint_sha256=meta['checkpoint_sha256'],cache_ids=cp['cache_ids'],
                           train_pair_ids=[p.pair_id for p in pairs],source_split='train')
        save(root/f'scale/{name}_calibration.json',calibration)
        array(root/f'scale/train/{name}_predictions.npy',train_p)
        if name=='P-A1':array(root/'scale/train/teachers.npy',train_t)
        else:
            if not np.array_equal(train_t,np.load(root/'scale/train/teachers.npy')):raise ValueError('Different Train teachers')
        samples=list(csv.DictReader((source/'samples.csv').open()))
        if len(samples)!=1000 or {s['split'] for s in samples}!={'val'}:raise ValueError('Wrong Validation')
        for file,checksum in meta['array_sha256'].items():
            if digest(source/file)!=checksum:raise ValueError('Validation array changed')
        raw=np.load(source/'predictions.npy',allow_pickle=False)
        t=np.load(source/'teachers.npy',allow_pickle=False)
        b=np.load(source/'baseline.npy',allow_pickle=False)
        if teachers is None:
            teachers,baseline,first_samples=t,b,samples
            array(root/'scale/embeddings/teacher.npy',t);array(root/'scale/embeddings/baseline.npy',b)
            table(root/'scale/samples.csv',samples)
        elif not np.array_equal(t,teachers) or not np.array_equal(b,baseline) or samples[0]['pair_id']!=first_samples[0]['pair_id']:
            raise ValueError('Validation correspondence differs')
        image_keys=[s['image_key'] for s in samples];audio_keys=[s['audio_key'] for s in samples]
        for method in ('A0','A1','A2'):
            values=scaled(raw,method,calibration)
            condition=name+'_'+method
            file='scale/embeddings/'+condition+'.npy';array(root/file,values)
            _,metrics=embedding_metrics(values,t)
            metrics.update(distance_metrics(values,t))
            rank=retrieval(values,t,image_keys,audio_keys)
            invariance=ranking_check(raw,values,t)
            original=read(source/'metrics.json')['projection']
            if abs(metrics['cosine']-original['cosine'])>1e-6:raise ValueError('Positive scale changed Cosine')
            save(root/f'scale/metrics/{condition}.json',{'embedding':metrics,'retrieval':rank,'invariance':invariance})
            cases.append({'condition':condition,'model':name,'method':method,'embedding_file':file,
                          'embedding_sha256':digest(root/file),'audio_contract':meta['audio_contract']})
        print('calibrated',name,'A1',calibration['A1_scale'],flush=True)
    save(root/'scale/metrics/baseline.json',{'embedding':distance_metrics(baseline,teachers),
        'retrieval':retrieval(baseline,teachers,image_keys,audio_keys)})
    cases.extend([{'condition':n,'model':n,'method':'reference','embedding_file':'scale/embeddings/'+n+'.npy',
                   'embedding_sha256':digest(root/('scale/embeddings/'+n+'.npy')),
                   'audio_contract':meta['audio_contract']} for n in ('teacher','baseline')])
    save(root/'scale/cases.json',cases)


def decode(tokens,books,depth):
    tokens=np.asarray(tokens)
    if not 1<=depth<=len(books) or tokens.ndim!=2 or tokens.shape[1]!=len(books):raise ValueError('Invalid RVQ depth/tokens')
    if not np.issubdtype(tokens.dtype,np.integer) or np.any(tokens<0) or np.any(tokens>=books.shape[1]):raise ValueError('Invalid token ID')
    result=np.zeros((len(tokens),books.shape[2]),np.float32)
    for level in range(depth):result+=books[level,tokens[:,level]]
    return result


def extract_codebooks(q):
    details={int(d['index']):d for d in q.get_tensor_details()}
    ops=q._get_ops_details()  # Read-only asset inspection, bound to recorded SHA.
    fc=[op for op in ops if op['op_name']=='FULLY_CONNECTED']
    if len(fc)!=12:raise ValueError('Unsupported RVQ graph: expected 12 distance FC ops')
    books,records=[],[]
    for level,op in enumerate(fc):
        residual,weight,bias=map(int,op['inputs'])
        if details[weight]['shape'].tolist()!=[1024,768]:raise ValueError('Unexpected codebook dimensions')
        # Distance = ||residual||² + (-2 C) @ residual + ||C||².
        book=(-.5*q.get_tensor(weight)).astype(np.float32)
        error=float(np.max(abs(np.sum(book.astype(np.float64)**2,axis=1)-q.get_tensor(bias))))
        if error>1e-6:raise ValueError('RVQ FC bias is not codebook squared norm')
        following=[o for o in ops if o['index']>op['index'] and
                   (level==11 or o['index']<fc[level+1]['index']) and o['op_name']=='GATHER']
        lookup_error=None
        if level<11:
            if len(following)!=1:raise ValueError('Missing RVQ residual lookup')
            code_index=int(following[0]['inputs'][0])
            lookup_error=float(np.max(abs(book-q.get_tensor(code_index))))
            if lookup_error!=0:raise ValueError('Gather codebook differs from recovered FC codebook')
        books.append(book)
        records.append({'level_1based':level+1,'fc_op_index':int(op['index']),
                        'residual_tensor':residual,'weight_tensor':weight,'bias_tensor':bias,
                        'weight_name':details[weight]['name'],'bias_max_abs_error':error,
                        'gather_max_abs_error':lookup_error,
                        'codeword_norms':describe(np.linalg.norm(book,axis=1)),
                        'codebook_sha256':hashlib.sha256(book.tobytes()).hexdigest()})
    return np.stack(books),records


def verify_reconstruction(path,books,values,default_tokens):
    from magenta_rt import musiccoca
    debug=musiccoca.Interpreter(model_path=str(path),experimental_preserve_all_tensors=True)
    debug.allocate_tensors()
    ops=debug._get_ops_details()
    residual_ops=[o for o in ops if o['op_name']=='SUB']
    if len(residual_ops)!=11:raise ValueError('Unsupported residual chain')
    max_error=0.;changed=0
    for row in (0,127,511,999):
        vector=values[row:row+1]
        debug.set_tensor(debug.get_input_details()[0]['index'],vector);debug.invoke()
        tokens=debug.get_tensor(debug.get_output_details()[0]['index']).reshape(1,12)
        changed+=int(np.any(tokens[0]!=default_tokens[row]))
        for depth,op in enumerate(residual_ops,1):
            residual=debug.get_tensor(int(op['outputs'][0]))
            error=float(np.max(abs(vector-decode(tokens,books,depth)-residual)))
            max_error=max(max_error,error)
    if max_error>1e-5:raise ValueError('Reconstruction disagrees with TFLite residuals')
    return {'sample_rows':[0,127,511,999],'residuals_checked_per_row':11,
            'maximum_residual_absolute_error':max_error,'debug_vs_default_token_changed_rows':changed,
            'last_level':'no final residual is exported; codebook12 recovered from -0.5*FC weight and squared-norm bias checked'}


def rvq(root):
    from magenta_rt import musiccoca,paths
    from projection.rvq import quantize_results
    cases=read(root/'scale/cases.json')
    resource=paths.musiccoca_dir();path=resource/'pretrained_vector_quantizer.tflite'
    expected=[a['sha256'] for a in cases[0]['audio_contract']['assets'] if a['name']==path.name]
    if expected!=[digest(path)]:raise ValueError('RVQ model differs from teacher cache')
    model=musiccoca.MusicCoCa(resource_dir=resource)
    books,graph=extract_codebooks(model._quantizer)
    array(root/'rvq/codebooks.npy',books)
    teacher=np.load(root/'scale/embeddings/teacher.npy');baseline=np.load(root/'scale/embeddings/baseline.npy')
    teacher_tokens=model.tokenize(teacher);baseline_tokens=model.tokenize(baseline)
    array(root/'rvq/reference/teacher_tokens.npy',teacher_tokens)
    array(root/'rvq/reference/baseline_tokens.npy',baseline_tokens)
    q_teachers={d:decode(teacher_tokens,books,d) for d in (6,12)}
    for d in (6,12):array(root/f'rvq/reconstructed/teacher_reference_{d}.npy',q_teachers[d])
    validations={'teacher':verify_reconstruction(path,books,teacher,teacher_tokens)}
    summaries,distribution_rows=[],[]
    for case in cases:
        name=case['condition'];values=np.load(root/case['embedding_file'],allow_pickle=False)
        if digest(root/case['embedding_file'])!=case['embedding_sha256']:raise ValueError('Scaled arrays changed')
        if name in ('teacher','baseline'):
            tokens=teacher_tokens if name=='teacher' else baseline_tokens
            metrics={}
            match=tokens==teacher_tokens
            metrics['predicted']={'match_rate_12':float(match.mean()),'match_rate_first_6':float(match[:,:6].mean()),
                                  'per_level_match_rate':match.mean(0).tolist()}
            array(root/f'rvq/{name}/predicted_tokens.npy',tokens)
        else:
            # Feed unchanged arrays/contract through the existing RVQ evaluator.
            src=root/f'scale/rvq_inputs/{name}';src.mkdir(parents=True)
            for file,v in (('predictions.npy',values),('teachers.npy',teacher),('baseline.npy',baseline)):
                array(src/file,v)
            metadata={'audio_contract':case['audio_contract'],'array_sha256':{n:digest(src/n) for n in
                       ('predictions.npy','teachers.npy','baseline.npy')},'split':'val',
                      'scaling':case['method'],'source_embedding_sha256':case['embedding_sha256']}
            save(src/'evaluation.json',metadata)
            metrics=quantize_results(src,root/f'rvq/{name}',resource_dir=resource)
            tokens=np.load(root/f'rvq/{name}/predicted_tokens.npy')
            if not np.array_equal(np.load(root/f'rvq/{name}/teacher_tokens.npy'),teacher_tokens):raise ValueError('Teacher token mismatch')
            if case['method']=='A0' and not np.array_equal(tokens,np.load(TRAIN/f"{case['model']}_val_rvq/predicted_tokens.npy")):
                raise ValueError('Raw tokens differ from previous Validation')
        validations[name]=verify_reconstruction(path,books,values,tokens)
        post={}
        for depth in (6,12):
            recovered=decode(tokens,books,depth)
            array(root/f'rvq/reconstructed/{name}_{depth}.npy',recovered)
            post[str(depth)]={'vs_quantized_teacher':distance_metrics(recovered,q_teachers[depth]),
                              'self_quantization_error':distance_metrics(recovered,values),
                              'teacher_quantization_error':distance_metrics(q_teachers[depth],teacher)}
        match=tokens==teacher_tokens
        diversity={'unique_sequences_12':len(np.unique(tokens,axis=0)),
                   'unique_sequences_first_6':len(np.unique(tokens[:,:6],axis=0)),
                   'all_12_match_count':int(match.all(1).sum()),'all_first_6_match_count':int(match[:,:6].all(1).sum())}
        for level in range(12):
            _,counts=np.unique(tokens[:,level],return_counts=True);prob=counts/len(tokens)
            distribution_rows.append({'condition':name,'level_1based':level+1,
                'token_match_rate':float(match[:,level].mean()),'unique_tokens':len(counts),
                'entropy_bits':float(-np.sum(prob*np.log2(prob)))})
        result={'tokens':metrics['predicted'],'post_quantization':post,'diversity':diversity}
        save(root/f'rvq/metrics/{name}.json',result)
        summaries.append({'condition':name,'token_match_6':metrics['predicted']['match_rate_first_6'],
            'token_match_12':metrics['predicted']['match_rate_12'],
            'post_l2_6':post['6']['vs_quantized_teacher']['l2']['mean'],
            'post_cosine_6':post['6']['vs_quantized_teacher']['cosine'],
            'post_l2_12':post['12']['vs_quantized_teacher']['l2']['mean'],
            'post_cosine_12':post['12']['vs_quantized_teacher']['cosine'],**diversity})
        print('RVQ',name,'first6',metrics['predicted']['match_rate_first_6'],flush=True)
    table(root/'rvq/metrics/summary.csv',summaries)
    table(root/'rvq/metrics/token_distributions.csv',distribution_rows)
    save(root/'rvq/graph_validation.json',{'quantizer_path':str(path),'quantizer_sha256':digest(path),
        'public_output':'int32[12,1] token IDs only','reconstruction':'sum of selected codeword vectors, first k levels',
        'fc_weight_identity':'W=-2*C, bias=sum(C*C); graph has no input normalization',
        'level_metadata':graph,'runtime_residual_checks':validations})


def select(root):
    from projection.cache import Cache
    from projection.inference import ProjectionPredictor
    import torch
    torch.set_num_threads(4)
    # Choose one common correction method, with a rule fixed before listening.
    scores=[]
    for method in ('A1','A2'):
        rows=[read(root/f'rvq/metrics/{model}_{method}.json') for model in ('P-A1','P-A2')]
        scores.append({'method':method,'mean_token_match_first6':float(np.mean([r['tokens']['match_rate_first_6'] for r in rows])),
                       'mean_post_cosine_first6':float(np.mean([r['post_quantization']['6']['vs_quantized_teacher']['cosine'] for r in rows])),
                       'mean_post_l2_first6':float(np.mean([r['post_quantization']['6']['vs_quantized_teacher']['l2']['mean'] for r in rows]))})
    chosen=max(scores,key=lambda r:(r['mean_token_match_first6'],r['mean_post_cosine_first6'],-r['mean_post_l2_first6']))['method']
    samples=list(csv.DictReader((root/'scale/samples.csv').open()))
    image_features=[];caches=[]
    for encoder in ('clip','imagebind'):
        cache=Cache(CACHES/(encoder+'_cache'),'image');caches.append(cache)
        image_features.append(np.stack([cache.image(s['pair_id']) for s in samples]).astype(np.float64))
    teacher=np.load(root/'scale/embeddings/teacher.npy').astype(np.float64)
    features=image_features+[teacher]
    unit=[v/np.linalg.norm(v,axis=1)[:,None] for v in features]
    joint=np.concatenate(unit,axis=1)/np.sqrt(3.)
    rng=np.random.default_rng(42);selected=[int(rng.integers(len(samples)))];distances=[None]
    nearest=np.full(len(samples),np.inf)
    while len(selected)<8:
        nearest=np.minimum(nearest,np.maximum(0,2-2*(joint@joint[selected[-1]])))
        nearest[selected]=-np.inf
        index=int(np.argmax(nearest));selected.append(index);distances.append(float(nearest[index]))
    pair_by_id={p.pair_id:p for p in caches[0].pairs}
    rows=[]
    for order,(index,distance) in enumerate(zip(selected,distances),1):
        sample=samples[index];pair=pair_by_id[sample['pair_id']]
        source=Path(pair.image_path);entry=caches[0].manifest['entries'][sample['image_key']]
        if digest(source)!=entry['source_sha256']:raise ValueError('Selected source image changed since cache extraction')
        file=f'generation/images/s{order:02d}{source.suffix.lower()}'
        (root/file).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,root/file)
        rows.append({'sample':f's{order:02d}','validation_row':index,'pair_id':sample['pair_id'],
                     'image_id':sample['image_id'],'audio_id':sample['audio_id'],'image_file':file,
                     'source_image':str(source),'source_image_sha256':digest(source),
                     'nearest_selected_squared_joint_distance_at_selection':distance,
                     'reason':'seed42 first sample' if order==1 else 'maximum minimum distance to prior samples in equally weighted CLIP/ImageBind/MusicCoCa unit-feature space'})
    checks={}
    for model,cache in zip(('P-A1','P-A2'),caches):
        predictor=ProjectionPredictor(TRAIN/model/'best.pt','cpu')
        x=np.stack([cache.image(samples[i]['pair_id']) for i in selected])
        predicted=predictor.predict_features(x,cache.manifest['contract'])
        saved=np.load(root/f'scale/embeddings/{model}_A0.npy')[selected]
        if not np.allclose(predicted,saved,rtol=1e-5,atol=1e-6):raise ValueError('Selected image features do not reproduce exported Projection output')
        checks[model]={'maximum_absolute_difference':float(np.max(abs(predicted-saved))),
                       'checkpoint_sha256':digest(TRAIN/model/'best.pt'),
                       'generation_source':'validated full-Validation export, preserving exact experiment-A/B vectors',
                       'image_encoder':'existing frozen image cache; source images SHA-verified; no text encoder/mapper'}
    save(root/'generation/selection.json',{'method':chosen,'correction_candidates':scores,
         'correction_rule':'maximize mean first6 Token agreement across P-A1/P-A2 among A1/A2; tie: quantized Cosine then L2',
         'image_selection':'seed42 farthest-point, equal-weight unit CLIP image + ImageBind image + MusicCoCa teacher; no prediction errors, ranks, tokens or generated results used',
         'feature_diversity_is_proxy':'does not guarantee balanced human style/genre categories',
         'samples':rows,'cached_pipeline_checks':checks})
    table(root/'generation/selection.csv',rows)
    print('selected correction',chosen,'image rows',selected,flush=True)


def generate(root,seconds=20.):
    from scripts.musiccoca_audio_baseline import require_idle_gpu
    require_idle_gpu()
    if not 15<=seconds<=30:raise ValueError('First comparison expects 15-30 seconds')
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
    from magenta_rt import MagentaRT2Jax,musiccoca,paths
    from magenta_rt.live_compat import mask_musiccoca_tail
    import soundfile as sf
    import jax
    checkpoint=paths.checkpoints_dir()/'mrt2_small.safetensors'
    if not checkpoint.is_file():raise ValueError('Local MRT2 Small checkpoint missing')
    selection=read(root/'generation/selection.json');method=selection['method']
    quantizer=musiccoca.MusicCoCa()
    started=time.perf_counter()
    mrt=MagentaRT2Jax(size='mrt2_small',checkpoint=str(checkpoint),style_model=quantizer,
        temperature=1.1,top_k=50,cfg_musiccoca=1.6,cfg_notes=2.4,cfg_drums=4.0,
        musiccoca_masked_tail_levels=6,int16_outputs=False,num_cfgs=2)
    settings={'model':'mrt2_small','checkpoint':str(checkpoint),'checkpoint_sha256':digest(checkpoint),
              'temperature':1.1,'top_k':50,'cfg_musiccoca':1.6,'cfg_notes':2.4,'cfg_drums':4.,
              'masked_tail_levels':6,'num_cfgs':2,'notes':[-1]*128,'drums':[-1],
              'generation_seed':0,'parameter_rng_seed':42,'seed_source':'unchanged MagentaRT2System._compile fixed RNG; state=None for each condition',
              'seconds':seconds,'frames':int(math.ceil(seconds*25)), 'int16_outputs':False,
              'wav_subtype':'FLOAT','output_gain':1.,'sample_rate':48000,'channels':2,
              'initialization_seconds':time.perf_counter()-started,'jax_version':jax.__version__,
              'jax_devices':[str(d) for d in jax.devices()],
              'system_source_sha256':digest(REPO/'magenta_rt/jax/system.py'),
              'quantizer_sha256':digest(paths.musiccoca_dir()/'pretrained_vector_quantizer.tflite')}
    save(root/'generation/settings.json',settings)
    (root/'generation/audio').mkdir()
    cases=[]
    for sample in selection['samples']:
        for model in ('P-A1','P-A2'):
            for m in ('A0',method):cases.append((sample,model+'_'+m))
        cases.append((sample,'teacher'))
    cases.append(({'sample':'shared','validation_row':0,'pair_id':'Train mean for all images'},'baseline'))
    rows=[];repro=None
    for index,(sample,condition) in enumerate(cases):
        values=np.load(root/f'scale/embeddings/{condition}.npy',allow_pickle=False)
        vector=values[sample['validation_row']]
        expected=np.load(root/f'rvq/{condition}/predicted_tokens.npy')[sample['validation_row']]
        if not np.array_equal(mrt.tokenize_style(vector),expected):raise ValueError('Generation RVQ differs from experiment B')
        started=time.perf_counter()
        waveform,_=mrt.generate(style=vector,frames=settings['frames'],state=None,notes=[-1]*128,drums=[-1])
        elapsed=time.perf_counter()-started
        samples=np.asarray(waveform.samples,np.float32)
        if waveform.sample_rate!=48000 or samples.shape!=(settings['frames']*1920,2) or not np.isfinite(samples).all():
            raise ValueError('Invalid generated waveform')
        rms=float(np.sqrt(np.mean(samples.astype(np.float64)**2)))
        if rms<1e-6:raise ValueError('Silent generated waveform')
        if index==0:
            repeat,_=mrt.generate(style=vector,frames=settings['frames'],state=None,notes=[-1]*128,drums=[-1])
            repro={'condition':condition,'sample':sample['sample'],'bitwise_equal':bool(np.array_equal(samples,repeat.samples)),
                   'maximum_absolute_difference':float(np.max(abs(samples-repeat.samples))),
                   'limitation':'single device/software environment repeat; no claim of cross-platform bitwise reproducibility'}
            save(root/'generation/reproducibility.json',repro)
        filename=f"audio/{sample['sample']}_{condition}.wav"
        with (root/'generation'/filename).open('xb') as file:
            sf.write(file,samples,waveform.sample_rate,format='WAV',subtype='FLOAT')
        actual,rate=sf.read(root/'generation'/filename,dtype='float32',always_2d=True)
        if rate!=48000 or not np.array_equal(actual,samples):raise ValueError('WAV roundtrip changed samples')
        rows.append({'sample':sample['sample'],'pair_id':sample['pair_id'],'validation_row':sample['validation_row'],
                     'condition':condition,'wav_file':filename,'seconds':waveform.seconds,'frames':settings['frames'],
                     'sample_rate':rate,'channels':2,'rms':rms,'peak':float(np.max(abs(samples))),
                     'fraction_abs_ge_1':float(np.mean(abs(samples)>=1)),
                     'fraction_exact_zero':float(np.mean(samples==0)), 'nonfinite_samples':0,
                     'generation_seconds':elapsed,'wav_sha256':digest(root/'generation'/filename),
                     'embedding_sha256':hashlib.sha256(vector.tobytes()).hexdigest(),
                     'tokens_12':expected.tolist(),'generation_tokens_before_offset':mask_musiccoca_tail(expected.tolist(),6)})
        print('WAV',len(rows),'/',len(cases),sample['sample'],condition,round(elapsed,2),'s',flush=True)
    table(root/'generation/manifest.csv',rows)
    save(root/'generation/manifest.json',rows)
    page=['<!doctype html><html lang="ja"><meta charset="utf-8"><title>Art2Mus listening comparison</title>',
          '<style>body{font-family:sans-serif;margin:24px}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:8px}img{max-width:260px;max-height:240px}audio{width:250px}</style>',
          f'<h1>Art2Mus listening comparison</h1><p>8 images, Raw vs {html.escape(method)}, MRT2 Small, {seconds:g}s, fixed seed 0. Audio quality/style suitability requires your listening.</p>',
          '<p>Each condition uses fresh state, first 6 RVQ levels, masked MIDI/drums. Teacher is a style-conditioned generation, not the source audio. Baseline is one shared Train-mean generation.</p>',
          '<table><tr><th>Image / pair</th>']
    columns=['P-A1_A0','P-A1_'+method,'P-A2_A0','P-A2_'+method,'teacher','baseline']
    page.extend('<th>'+html.escape(c)+'</th>' for c in columns);page.append('</tr>')
    for s in selection['samples']:
        relative=Path(s['image_file']).relative_to('generation')
        page.append(f'<tr><td><img src="{html.escape(str(relative))}"><br>{html.escape(s["sample"])} / {html.escape(s["pair_id"])}</td>')
        for condition in columns:
            row=next(r for r in rows if r['condition']==condition and r['sample']==('shared' if condition=='baseline' else s['sample']))
            page.append(f'<td><audio controls preload="none" src="{html.escape(row["wav_file"])}"></audio><br><a href="{html.escape(row["wav_file"])}">WAV</a></td>')
        page.append('</tr>')
    page.append('</table></html>')
    with (root/'generation/index.html').open('x') as file:file.write('\n'.join(page))
    save(root/'generation/verification.json',{'status':'passed','wav_count':len(rows),
        'nonfinite_wavs':0,'silent_wavs':0,'overrange_wavs':sum(r['fraction_abs_ge_1']>0 for r in rows),
        'all_wav_roundtrips_bitwise_equal':True,'repeat':repro,
        'no_quality_judgement':'files prepared for human listening; no inferred musical/style quality'})
    if digest(checkpoint)!=settings['checkpoint_sha256']:raise ValueError('MRT2 weights changed')


def audit(root):
    before=read(root/'reports/inputs_before.json');changed=[]
    for file,old in before.items():
        p=Path(file)
        if not p.exists():changed.append(file);continue
        s=p.stat()
        if s.st_size!=old['size'] or s.st_mtime_ns!=old['mtime_ns'] or ('sha256' in old and digest(p)!=old['sha256']):changed.append(file)
    if changed:raise ValueError('Original artifacts changed: '+repr(changed))
    if list(TRAIN.glob('P-A*_test*')):raise ValueError('Unexpected Test output')
    save(root/'reports/input_integrity_after.json',{'status':'passed','protected_files':len(before),
        'content_hash_checked':sum('sha256' in v for v in before.values()),'changed_files':changed,
        'test_feature_contents_read':False,'training_performed':False,
        'cache_array_audit':'all sizes/mtimes unchanged; accessed Train/Validation features verified by existing loader SHA checks'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','rvq','select','generate','audit'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=20.)
    p.add_argument('--retry-failed',action='store_true',help='Preserve failed RVQ inspection record and retry only before any RVQ output exists')
    args=p.parse_args();root=args.output_dir.resolve()
    if args.phase=='prepare':root.mkdir(parents=True,exist_ok=False)
    elif not root.is_dir():p.error('Run prepare first')
    stage=root/'reports'/('stage_'+args.phase+'.json')
    if stage.exists():
        if not (args.retry_failed and args.phase=='rvq' and read(stage)['status']=='failed' and not (root/'rvq').exists()):
            p.error('Stage already recorded; preserve existing output and use a new experiment directory')
        stage=stage.with_name('stage_rvq_retry001.json')
        if stage.exists():p.error('Retry already recorded; use a new experiment directory')
    stage.parent.mkdir(exist_ok=True)
    record={'status':'running','command':[sys.executable,'-B',*sys.argv],
            'started_utc':datetime.now(timezone.utc).isoformat(),'script_sha256':digest(__file__),
            'python':sys.version,'numpy':np.__version__}
    save(stage,record);started=time.perf_counter()
    try:
        globals()[args.phase](root,**({'seconds':args.seconds} if args.phase=='generate' else {}))
        record['status']='complete'
    except Exception as exc:
        record.update(status='failed',exception=repr(exc));raise
    finally:
        record['seconds']=time.perf_counter()-started
        temporary=stage.with_suffix('.tmp');temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(stage)


if __name__=='__main__':main()
