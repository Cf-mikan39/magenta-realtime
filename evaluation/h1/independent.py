"""Optional pinned local CLAP. No downloads; never used for conditioning."""
import ast
import subprocess
from .common import *
from .analysis import load_clips,feature_metrics

def decode(path,start,duration):
    p=subprocess.run(['ffmpeg','-v','error','-ss',str(start),'-i',str(path),'-t',str(duration),'-f','f32le','-ar','48000','-ac','1','pipe:1'],capture_output=True,check=True)
    a=np.frombuffer(p.stdout,dtype='<f4').copy()
    if not len(a) or not np.isfinite(a).all():raise ValueError('Independent audio decode failed')
    return a

def analyze(plan,root,adapter=None):
    c=plan['config']['audio_analysis'];cfg=c['clap']
    if not cfg['enabled']:raise ValueError('Independent model is disabled; no automatic download')
    if adapter is None:
        import torch
        from transformers import ClapModel,ClapProcessor
        from projection.common import checked_device
        device=checked_device(plan['config']['device']);path=absolute(cfg['weights'])
        for file,sha in cfg['sha256_files'].items():
            if digest(path/file)!=sha:raise ValueError('CLAP model SHA changed')
        model=ClapModel.from_pretrained(str(path),local_files_only=True).eval().requires_grad_(False).to(device)
        processor=ClapProcessor.from_pretrained(str(path),local_files_only=True)
        class Adapter:
            def audio(self,a):
                # Fixed nonoverlapping10s windows, last window zero-padded.
                windows=[np.pad(a[i:i+480000],(0,max(0,480000-len(a[i:i+480000])))) for i in range(0,len(a),480000)]
                inputs=processor(audios=windows,sampling_rate=48000,return_tensors='pt',padding=True)
                with torch.inference_mode():v=model.get_audio_features(**{k:x.to(device) for k,x in inputs.items()}).cpu().float().numpy()
                return unit(unit(v).mean(0))
            def text(self,texts):
                inputs=processor(text=texts,return_tensors='pt',padding=True)
                with torch.inference_mode():v=model.get_text_features(**{k:x.to(device) for k,x in inputs.items()}).cpu().float().numpy()
                return unit(v)
        adapter=Adapter()
    rows=plan['selected'];clips=load_clips(plan,root);lookup={(c['image_id'],c['method']):c for c in clips}
    output=root/'metrics/independent';output.mkdir(parents=True,exist_ok=False)
    references=np.stack([adapter.audio(decode(row['audio_path'],row['start_seconds'],row['end_seconds']-row['start_seconds'])) for row in rows])
    array(output/'reference_audio_features.npy',references)
    result={'status':'complete','encoder':cfg,'versions':{},'meaning':'Independent audio/reference and zero-shot attribute proxy; NOT direct image-music fit or musical quality',
            'label_template':c['label_template'],'labels':c['labels'],'methods':{},
            'preprocess':{'decoder':'ffmpeg float32 mono48kHz','windows':'10s nonoverlapping; zero-pad final partial window',
                'pooling':'L2 each window, arithmetic mean, final L2','reference':'fixed start/end from preregistered dataset rows; <=20s',
                'not_teacher':'reference audio is used only by the independent evaluator, never by MusicCoCa or conditioning'}}
    import importlib.metadata
    result['versions']={k:importlib.metadata.version(k) for k in ('numpy','transformers','torch')}
    texts={k:adapter.text([c['label_template'].format(label=x) for x in labels]) for k,labels in c['labels'].items()}
    paired=[]
    for method in plan['methods']:
        features=np.stack([adapter.audio(decode(root/lookup[(r['id'],method)]['wav'],0,plan['seconds'])) for r in rows])
        array(output/(method+'_features.npy'),features)
        metrics=feature_metrics(features,references,rows);attributes={};records=[]
        for k,labels in c['labels'].items():
            scores=unit(features)@unit(texts[k]).T;pred=np.argmax(scores,1)
            ref_scores=unit(references)@unit(texts[k]).T
            attributes[k]={'top1_reference_prediction_agreement':float(np.mean(pred==np.argmax(ref_scores,1))),
                'labels':labels,'score_kind':'cosine similarities; not calibrated probabilities'}
            gold=[];coverage=[]
            for i,row in enumerate(rows):
                if k=='instruments':
                    targets=set(ast.literal_eval(row['lead_instruments']))|set(ast.literal_eval(row['supporting_instruments']))
                else:targets={str(row['genre' if k=='genre' else 'emotion'])}
                eligible=targets&set(labels);coverage.append(bool(eligible))
                if eligible:gold.append(labels[pred[i]] in eligible)
            attributes[k].update(annotation_coverage=sum(coverage),annotation_top1_hit=float(np.mean(gold)) if gold else None,
                annotation_note='Fixed Train-derived vocabulary; absent Test labels are not added. Dataset labels and zero-shot predictions are imperfect proxies.')
            for i,r in enumerate(rows):
                records.append({'id':r['id'],'attribute':k,'top1':labels[pred[i]],'scores':scores[i].tolist()})
        metrics['attributes']=attributes;result['methods'][method]=metrics
        save(output/(method+'_attribute_estimates.json'),records)
        for i,r in enumerate(rows):paired.append({'image_id':r['id'],'method':method,'reference_cosine':metrics['paired_reference_cosine'][i]})
    from .analysis import paired_summary
    result['paired_reference_cosine']=paired_summary(paired,'reference_cosine',repeats=c['bootstrap_repeats'])
    groups={'VLM':['V1','V2','V3'],'Direct':['D1','D2','D3','D4'],'Direct-Audio':['D1','D2'],'Direct-Text':['D3','D4'],'CLIP':['D1','D3'],'ImageBind':['D2','D4']}
    grouped=[]
    for row in rows:
        for label,methods in groups.items():
            subset=[v['reference_cosine'] for v in paired if v['image_id']==row['id'] and v['method'] in methods]
            if len(subset)==len(methods):grouped.append({'image_id':row['id'],'method':label,'reference_cosine':float(np.mean(subset))})
    result['grouped_reference_cosine']=paired_summary(grouped,'reference_cosine',repeats=c['bootstrap_repeats'])
    # Stratified paired comparisons retain test metadata only in private reports.
    result['by_attribute']={}
    for field in ('genre','emotion'):
        result['by_attribute'][field]={}
        for label in sorted({str(r.get(field,'unknown')) for r in rows}):
            ids={r['id'] for r in rows if str(r.get(field,'unknown'))==label}
            result['by_attribute'][field][label]=paired_summary([r for r in paired if r['image_id'] in ids],'reference_cosine',repeats=c['bootstrap_repeats'])
    result['files']={str(p.relative_to(root)):digest(p) for p in output.rglob('*') if p.is_file()}
    save(root/'metrics/independent.json',result)
