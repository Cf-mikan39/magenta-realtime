"""Separate resumable Validation experiments and a one-way Calibration/Audit gate."""
from pathlib import Path
import csv
import json
import os
import time
import numpy as np
from evaluation.h1.common import ROOT, absolute, atomic, read, digest, identity
from evaluation.h1.metrics.pipeline import cached, verify_complete
from evaluation.h1.metrics.reports import load_arrays
from evaluation.h1.metrics.audio import prepare
from .data import OUT, PILOT, VALID, plan, immutable, signed, verify_signed
from .statistics import analyze, relative_pilot, sensitivity_difference, target


def taxonomies():
    return {k: read(OUT / 'label_mapping' / (k+'_candidate.json')) for k in ('genre','instrument')}


def provenance(config):
    return {'plan_sha':config['sha256'],'model_sha':{k:v['sha256'] for k,v in config['models'].items()},
            'runtime':config['runtime'],'code_sha':config['code_sha'],'split':'val','test_access':'none'}


def condition(row, name, config):
    policy = dict(config['preprocessing'])
    policy.update(start_seconds=0., seconds=20., gain=.125)
    if name=='middle20': policy['start_seconds'] = max(0.,(row['seconds']-20)/2)
    elif name=='end20': policy['start_seconds'] = max(0.,row['seconds']-20)
    elif name=='first60': policy['seconds'] = 60.
    elif name=='gain_00625': policy['gain'] = .0625
    elif name=='gain_025': policy['gain'] = .25
    elif name!='baseline': raise ValueError('Unregistered condition')
    return policy


class TagModel:
    def __init__(self, config):
        from essentia.standard import TensorflowPredictEffnetDiscogs, TensorflowPredict2D
        assets = config['models']
        self.embed = TensorflowPredictEffnetDiscogs(graphFilename=str(absolute(assets['effnet']['path'])), output='PartitionedCall:1')
        self.heads = {k: TensorflowPredict2D(graphFilename=str(absolute(assets[k]['path'])), input='model/Placeholder', output='model/Sigmoid') for k in ('genre','instrument')}

    def __call__(self, wave):
        from evaluation.h1.metrics.adapters import predict_mean
        embedding = np.asarray(self.embed(wave))
        if embedding.ndim != 2 or embedding.shape[1] != 1280 or not np.isfinite(embedding).all():
            raise ValueError('Discogs embedding shape/range mismatch')
        result = {}
        for kind,n in [('genre',87),('instrument',40)]:
            patches, mean = predict_mean(self.heads[kind],embedding,n)
            if np.any((patches<0)|(patches>1)):
                raise ValueError('Head did not return independent Sigmoid scores')
            result[kind+'_patch_scores'] = patches
            result[kind+'_scores'] = mean
        return result


def validate_audio(row):
    path = Path(row['path']).resolve()
    if row['split']!='val' or not path.is_relative_to((VALID/'audio').resolve()):
        raise ValueError('Only Validation Reference inference is allowed')
    st = path.stat()
    if {'size':st.st_size,'mtime_ns':st.st_mtime_ns} != row['audio_stat']:
        raise ValueError('Validation source changed')
    file = OUT / 'reference_predictions/source_sha' / (row['id']+'.json')
    if file.exists():
        value = verify_signed(read(file))
        if value['audio_stat']!=row['audio_stat'] or value['path']!=str(path):
            raise ValueError('Source SHA cache no longer matches immutable source stat')
        return value['audio_sha']
    sha = digest(path)
    immutable(file, signed({'id':row['id'], 'path':str(path), 'audio_stat':row['audio_stat'], 'audio_sha':sha}))
    return sha


def predict(rows, name, config):
    if name not in config['sensitivity_conditions']:
        raise ValueError('Unregistered condition')
    pilot = {r['image_id']:r for r in read(PILOT/'features/essentia_tags.json')['records'] if r['method']=='Reference'}
    model, completed, skipped = None, [], []
    started = time.monotonic()
    for i,row in enumerate(rows):
        policy = condition(row,name,config)
        if row['seconds'] < policy['seconds']:
            skipped.append({'id':row['id'],'reason':'shorter than fixed interval; no padding','seconds':row['seconds']})
            continue
        sha = validate_audio(row)
        payload = {'audio_sha':sha,'policy':policy,'rate':16000,'models':config['models'], 'runtime':config['runtime'], 'code_sha':config['code_sha']}
        key = identity(payload)
        def produce():
            nonlocal model
            # Exact baseline Pilot records reuse the sealed raw head outputs.
            if name=='baseline' and row['id'] in pilot:
                old = pilot[row['id']]
                if old['audio_sha']!=sha:
                    raise ValueError('Pilot source SHA mismatch')
                diagnostic = old['feature_cache']['diagnostic']
                if diagnostic['policy']!=policy:
                    raise ValueError('Pilot preprocessing differs; refuse implicit conversion')
                features = load_arrays(old['feature_cache'])
                features = {k:v for k,v in features.items() if k.startswith(('genre_','instrument_'))}
                return features, diagnostic | {'reuse':'sealed AGENTS21 Pilot','source_feature_sha':old['feature_cache']['sha256']}
            wave, diagnostic = prepare(row['path'],sha,policy,16000)
            if model is None:
                model = TagModel(config)
            return model(wave), diagnostic
        try:
            value = cached(OUT/'cache',key,produce)
        except ValueError as error:
            if 'exceeds frozen range' not in str(error):
                raise
            skipped.append({'id':row['id'],'reason':'unsafe peak, condition excluded without clipping','policy':policy})
            continue
        completed.append({'id':row['id'],'group_id':row['group_id'],'partition':row['partition'],'split':'val',
                          'audio_sha':sha,'policy':policy,'condition':name,'plan_sha':config['sha256'],
                          'model_sha':{k:v['sha256'] for k,v in config['models'].items()},'feature_cache':value})
        if (i+1)%10==0 or i+1==len(rows):
            progress={'condition':name,'partition':rows[0]['partition'],'done':i+1,'total':len(rows),'completed':len(completed),'skipped':len(skipped),'elapsed_seconds':time.monotonic()-started}
            atomic(OUT/'reference_predictions/progress.json',progress)
            print(json.dumps(progress),flush=True)
    return {'condition':name,'records':completed,'skipped':skipped,'elapsed_seconds':time.monotonic()-started,
            'plan_sha':config['sha256']}


def load_prediction(value):
    return {r['id']:load_arrays(r['feature_cache']) for r in value['records']}


def write_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=sorted({k for r in rows for k in r})
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)


def analyze_existing():
    config=plan()
    verify_complete(PILOT,read(PILOT/'complete.json'))
    stage=read(PILOT/'features/essentia_tags.json')
    features={r['sample_id']:load_arrays(r['feature_cache']) for r in stage['records']}
    result=relative_pilot(stage['records'],features)
    atomic(OUT/'reports/existing_relative.json',result)
    # Strict/legacy/family Reference analysis, plus independent re-inference of one known input.
    existing={r['image_id']:r for r in stage['records'] if r['method']=='Reference'}
    rows=[r for r in config['records'] if r['id'] in existing]
    score_differences=[]
    maps=taxonomies()
    for row in rows:
        reference=features[existing[row['id']]['sample_id']]
        for generated in [r for r in stage['records'] if r['image_id']==row['id'] and r['method']!='Reference']:
            for kind in ('genre','instrument'):
                pp,_=target(row,kind,maps[kind],'legacy')
                gen=features[generated['sample_id']][kind+'_scores']
                ref=reference[kind+'_scores']
                score_differences.append({'id':row['id'],'group_id':row['group_id'],'method':generated['method'],'kind':kind,
                    'reference_annotation_score':float(ref[pp].mean()) if pp else None,
                    'generated_annotation_score':float(gen[pp].mean()) if pp else None,
                    'generated_minus_reference':float((gen[pp]-ref[pp]).mean()) if pp else None,
                    'plan_sha':config['sha256'],'generated_audio_sha':generated['audio_sha'],'reference_audio_sha':existing[row['id']]['audio_sha']})
    write_csv(OUT/'reports/existing_annotation_score_differences.csv',score_differences)
    result=analyze(rows,{i:features[v['sample_id']] for i,v in existing.items()},taxonomies())
    result['provenance']=provenance(config)
    atomic(OUT/'reports/existing_reference.json',result)
    row=rows[0]
    old=existing[row['id']]
    wave, diagnostic=prepare(row['path'],old['audio_sha'],old['feature_cache']['diagnostic']['policy'],16000)
    actual=TagModel(config)(wave)
    errors={key:float(np.max(abs(actual[key]-features[old['sample_id']][key]))) for key in actual}
    if max(errors.values())>1e-5:
        raise ValueError('Official tensor chain no longer reproduces saved Pilot')
    check={'status':'passed','id':row['id'],'independent_reinference_vs_saved_pilot_max_abs_error':errors,
           'input':{'sample_rate':16000,'mono':'arithmetic mean','gain':.125,'resampler':'scipy resample_poly Kaiser5; differs from official MonoLoader resampler'},
           'effnet_output':'PartitionedCall:1 (1280D embedding), NOT PartitionedCall:0 (400 native Discogs genres)',
           'head_input':'model/Placeholder','head_output':'model/Sigmoid','genre_dimension':87,'instrument_dimension':40,
           'label_order_sha':{k:digest(ROOT/'evaluation/h1/metrics/metadata'/ (k+'.json')) for k in ('genre','instrument')},
           'aggregation':'arithmetic mean of native per-patch Sigmoid outputs; no extra sigmoid/softmax',
           'official_amplitude_note':'Official MonoLoader example applies no explicit gain/RMS normalization. Existing shared gain is a separate diagnostic factor, not a mandatory model convention.'}
    atomic(OUT/'preflight/wiring_check.json',check)
    return check


def run_calibration():
    config=plan()
    if (OUT/'audit/started.json').exists():
        raise ValueError('Calibration is closed after Audit starts; retain existing results')
    rows=[r for r in config['records'] if r['partition']=='calibration']
    file=OUT/'reference_predictions/calibration_baseline.json'
    prediction=predict(rows,'baseline',config)
    atomic(file,prediction)
    used={r['id'] for r in prediction['records']}
    result=analyze([r for r in rows if r['id'] in used],load_prediction(prediction),taxonomies())
    result['provenance']=provenance(config)
    atomic(OUT/'reports/calibration_baseline.json',result)
    write_csv(OUT/'reports/calibration_per_sample.csv',result['per_sample'])
    return {'status':'complete','partition':'calibration','images':len(used),'skipped':len(prediction['skipped'])}


def run_sensitivity():
    config=plan()
    if (OUT/'audit/started.json').exists():
        raise ValueError('No further Calibration sensitivity selection after Audit started')
    base=read(OUT/'reference_predictions/calibration_baseline.json')
    baseline=load_prediction(base)
    rows=[r for r in config['records'] if r['id'] in config['sensitivity_ids']]
    results={}
    for name in config['sensitivity_conditions'][1:]:
        folder='gain_sensitivity' if name.startswith('gain') else 'segment_sensitivity'
        prediction=predict(rows,name,config)
        atomic(OUT/folder/(name+'_predictions.json'),prediction)
        used={r['id'] for r in prediction['records']} & set(baseline)
        selected=[r for r in rows if r['id'] in used]
        f=load_prediction(prediction)
        analysis=analyze(selected,f,taxonomies(),definitions=('strict','family'))
        comparison=sensitivity_difference(selected,baseline,f,taxonomies())
        results[name]={'images':len(selected),'skipped':prediction['skipped'],'summary':analysis['summary'],'paired_difference_vs_baseline':comparison}
        results[name]['provenance']=provenance(config)
        atomic(OUT/folder/(name+'_analysis.json'),results[name])
        write_csv(OUT/folder/(name+'_per_sample.csv'),analysis['per_sample'])
    atomic(OUT/'reports/sensitivity.json',results)
    return {'status':'complete','conditions':{k:v['images'] for k,v in results.items()}}


def select_candidate():
    config=plan()
    destination=OUT/'label_mapping/candidate_protocol.json'
    if destination.exists():
        return verify_signed(read(destination))
    if (OUT/'audit/started.json').exists():
        raise ValueError('Candidate must be fixed before any Audit inference/analysis')
    calibration=read(OUT/'reports/calibration_baseline.json')
    sensitivity=read(OUT/'reports/sensitivity.json')
    recommendations={}
    for key,value in calibration['summary'].items():
        if key.endswith('/legacy'): continue
        enough=value['eligible_groups']>=20
        for metric, contrast in [('Score','paired_minus_nonmatching'),('Top-k Coverage','recall@5_paired_minus_nonmatching')]:
            evidence=value['metrics'].get(contrast)
            stable=enough and evidence is not None and evidence['ci95_group_bootstrap'][0]>0
            recommendations[key+'/'+metric]={'tier':'B' if stable else 'C','calibration_evidence':evidence,
                'reason':'Supplementary annotation proxy with positive group-bootstrap matched/control contrast; no human ground-truth or independent annotation completeness' if stable else 'Insufficient coverage/groups or matched/control contrast not established; retain as diagnosis only'}
        recommendations[key+'/Recall-F1@threshold']={'tier':'C','reason':'No verified negative annotation; threshold sweep is diagnostic, no recall/F1 maximization.'}
    value=signed({'schema':1,'plan_sha':config['sha256'],
                  'selection_data':'Validation Calibration Reference only; Direct-method scores never used for selection',
                  'calibration_summary_sha':digest(OUT/'reports/calibration_baseline.json'),
                  'sensitivity_summary_sha':digest(OUT/'reports/sensitivity.json'),
                  'preprocessing':config['preprocessing'], 'window':'first20','gain':.125,
                  'threshold':.5,'threshold_role':'diagnostic only; not selected for performance',
                  'recommendations':recommendations, 'primary_A':[],
                  'rationale':'Retain equal first20 duration and common gain. Taxonomies/contrasts were specified before predictions. A requires stronger independent validity than this incomplete-annotation check; B/C are provisional and Audit can downgrade, never retune.',
                  'family_mapping_sha':config['mapping_sha'], 'formal_config_update':False,'freeze':False})
    immutable(destination,value)
    candidate=read(ROOT/'evaluation/h1/metrics/configs/audio_metrics.json')
    candidate.update(candidate_only=True, agents23_review=value,
                     tag_metric_policy={'main':[],'supplementary':[k for k,v in recommendations.items() if v['tier']=='B'],
                                        'annotation_precision_f1':'not a primary metric; no verified negatives',
                                        'family_pooling':'max within fixed disjoint families; report separately from native classes'})
    immutable(ROOT/'evaluation/h1/tag_review/audio_metrics_candidate_agents23.json',candidate)
    return value


def audit():
    config=plan()
    candidate=verify_signed(read(OUT/'label_mapping/candidate_protocol.json'))
    if candidate['calibration_summary_sha']!=digest(OUT/'reports/calibration_baseline.json') or candidate['sensitivity_summary_sha']!=digest(OUT/'reports/sensitivity.json'):
        raise ValueError('Calibration results changed after candidate selection')
    done=OUT/'audit/complete.json'
    if done.exists():
        completion=read(done)
        if completion['candidate_sha']!=candidate['sha256']:
            raise ValueError('Audit already completed for a different candidate')
        for name,sha in completion['files'].items():
            if digest(OUT/name)!=sha: raise ValueError('Audit artifact changed')
        return {'status':'already_complete','candidate_sha':candidate['sha256'],'action':'verified existing results; no re-evaluation'}
    immutable(OUT/'audit/started.json',{'candidate_sha':candidate['sha256'],'plan_sha':config['sha256'],
                                      'rule':'One fixed-protocol Audit; interrupted inference resumes exact caches, no new setting selection'})
    rows=[r for r in config['records'] if r['partition']=='audit']
    prediction=predict(rows,'baseline',config)
    atomic(OUT/'audit/reference_predictions.json',prediction)
    used={r['id'] for r in prediction['records']}
    result=analyze([r for r in rows if r['id'] in used],load_prediction(prediction),taxonomies())
    result['provenance']=provenance(config)
    atomic(OUT/'audit/metrics.json',result)
    write_csv(OUT/'audit/per_sample.csv',result['per_sample'])
    files={str(p.relative_to(OUT)):digest(p) for p in [OUT/'audit/reference_predictions.json',OUT/'audit/metrics.json',OUT/'audit/per_sample.csv']}
    immutable(done,{'status':'complete','candidate_sha':candidate['sha256'],'plan_sha':config['sha256'],'files':files,'images':len(used),'groups':len({r['group_id'] for r in rows if r['id'] in used})})
    return read(done)
