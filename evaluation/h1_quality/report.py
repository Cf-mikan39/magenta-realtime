"""Saved scores only: paired/group-bootstrap summaries, tables and figures."""
from collections import defaultdict
import csv
import itertools
import math
from pathlib import Path
import subprocess
import uuid
import numpy as np
from scipy.stats import pearsonr, spearmanr

from .common import absolute, atomic, digest, identity, METHODS, python_path, read
from .pipeline import frozen, selected_rows, verify
from .records import checked

LABELS={'V1':'Gemini','V2':'Gemma','V3':'Qwen','D1':'Audio CLIP','D2':'Audio ImageBind',
        'D3':'Text CLIP','D4':'Text ImageBind'}
METRICS=('MI','PQ','CE','PC','CU','MI_window1','MI_window2','MI_second_minus_first')


def summary(values, groups, repetitions=2000, seed=20261215):
    values=np.asarray(values,np.float64)
    if len(values)!=len(groups) or not len(values) or not np.isfinite(values).all():
        raise ValueError('Missing/nonfinite scores; no imputation')
    unique=sorted(set(groups))
    members=[values[np.asarray(groups)==group] for group in unique]
    sums=np.asarray([v.sum() for v in members])
    counts=np.asarray([len(v) for v in members])
    rng=np.random.RandomState(seed)
    draws=rng.randint(0,len(unique),size=(repetitions,len(unique)))
    means=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
    return {'n':len(values),'annotation_groups':len(unique),'mean':float(values.mean()),
            'median':float(np.median(values)),'std':float(values.std(ddof=1)) if len(values)>1 else None,
            'mean_ci95':np.quantile(means,[.025,.975]).tolist(),
            'bootstrap_repetitions':repetitions,'seed':seed}


def analyze(rows, records, statistics):
    groups={r['image_id']:r['annotation_group_id'] for r in rows}
    ids=sorted(groups)
    scores=defaultdict(dict)
    for record in records:
        row=record['input']
        key=(row['image_id'],row['method'])
        if set(scores[key]) & set(record['scores']):
            raise ValueError('Duplicate backend scores')
        scores[key].update(record['scores'])
    if set(scores)!={(i,m) for i in ids for m in METHODS}:
        raise ValueError('Report requires complete common-image/method coverage')
    measured=set.intersection(*(set(s) for s in scores.values()))
    options={'repetitions':statistics['bootstrap_repetitions'],'seed':statistics['seed']}
    result={'methods':{},'paired_differences':{},'family_differences':{},
            'images':len(ids),'annotation_groups':len(set(groups.values())),
            'bootstrap_unit':'annotation_group, sample groups with replacement; retain every image in sampled groups',
            'ci':'95% percentile CI of mean; paired image differences before group bootstrap',
            'multiplicity':'Uncorrected CIs; exploratory multiple comparisons, not a definitive rank',
            'missing_metrics':[m for m in METRICS if m not in measured]}
    for metric in METRICS:
        if metric not in measured:
            continue
        arrays={method:np.array([scores[i,method][metric] for i in ids]) for method in METHODS}
        gs=[groups[i] for i in ids]
        result['methods'][metric]={m:summary(v,gs,**options) for m,v in arrays.items()}
        result['paired_differences'][metric]={a+'-'+b:summary(arrays[a]-arrays[b],gs,**options)
                                             for a,b in itertools.combinations(METHODS,2)}
        family={'VLM':np.mean([arrays[m] for m in ('V1','V2','V3')],axis=0),
                'Direct-Audio':np.mean([arrays[m] for m in ('D1','D2')],axis=0),
                'Direct-Text':np.mean([arrays[m] for m in ('D3','D4')],axis=0)}
        comparisons={a+'-'+b:summary(family[a]-family[b],gs,**options)
                     for a,b in itertools.combinations(family,2)}
        comparisons['Gemini-Direct-Audio']=summary(arrays['V1']-family['Direct-Audio'],gs,**options)
        result['family_differences'][metric]=comparisons
    return result,scores


def table(path, rows):
    if not rows:
        return
    with Path(path).open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def existing_relations(c, rows, scores, output):
    path=absolute(c['existing_metrics']['per_sample'])
    aggregate=absolute(c['existing_metrics']['aggregate'])
    source_root=absolute(c['h1_audio_evaluation'])
    completion=read(source_root/'complete.json')
    for value in (path,aggregate):
        if digest(value)!=completion['files'][str(value.relative_to(source_root))]:
            raise ValueError('Existing H1 scores changed')
    with path.open() as stream:
        old=list(csv.DictReader(stream))
    by={(r['image_id'],r['method']):r for r in old}
    if len(by)!=len(old):
        raise ValueError('Duplicate prior per-sample metrics')
    comparisons=[]
    columns=('target_va_distance','reference_va_distance','clap_audio_reference_cosine',
             'clap_audio_text_music_tags','clap_audio_text_music_caption')
    for method in METHODS:
        selected=[r for r in rows if r['method']==method]
        for metric in ('MI','PQ'):
            if metric not in scores[selected[0]['image_id'],method]:
                continue
            for column in columns:
                x=[];y=[]
                for row in selected:
                    key=(row['image_id'],method)
                    previous=by.get(key)
                    if previous is None or previous.get(column) in ('',None):
                        raise ValueError('Prior H1 image metric missing: '+column)
                    if (previous.get('audio_sha')!=row['audio_sha'] or
                        previous.get('generation_manifest_sha')!=row['generation_manifest_sha'] or
                        previous.get('annotation_group_id')!=row['annotation_group_id']):
                        raise ValueError('Prior/new metrics do not refer to the same generated audio')
                    # Existing per-sample table is tied by its sealed completion
                    # to the exact same H1 plan/audio SHA audit used for this run.
                    x.append(scores[key][metric]);y.append(float(previous[column]))
                variable=np.std(x)>0 and np.std(y)>0
                comparisons.append({'method':method,'quality_metric':metric,'prior_metric':column,'n':len(x),
                    'pearson':float(pearsonr(x,y).statistic) if variable else None,
                    'spearman':float(spearmanr(x,y).statistic) if variable else None})
    table(output/'descriptive_correlations.csv',comparisons)
    # FAD is copied at collection level; never correlated across image rows.
    metrics=read(aggregate)
    combined=[]
    for method in METHODS:
        selected=[r for r in rows if r['method']==method]
        item={'method':method,'label':LABELS[method]}
        for metric in ('MI','PQ'):
            values=[scores[r['image_id'],method].get(metric) for r in selected]
            item[metric+'_mean']=float(np.mean(values)) if all(v is not None for v in values) else None
        for name,space in (('FAD-VGGish','vggish'),('FAD-CLAP','clap_music')):
            fad=metrics['fad'].get(space)
            if fad is None:
                candidates=[key for key in metrics['fad'] if ('clap' in key if space=='clap_music' else key=='vggish')]
                if len(candidates)!=1:
                    raise ValueError('Missing/ambiguous prior FAD space')
                fad=metrics['fad'][candidates[0]]
            item[name]=fad['methods'][method]['value']
        for column in columns:
            item[column+'_mean']=float(np.mean([float(by[r['image_id'],method][column]) for r in selected]))
        combined.append(item)
    table(output/'quality_and_h1_metrics.csv',combined)
    atomic(output/'prior_aggregate_metrics.json',{'source':str(aggregate),'sha256':digest(aggregate),
           'metrics':metrics,'interpretation':'FAD is collection-level; not per-image quality correlation'},immutable=True)
    return {'per_sample_sha256':digest(path),'aggregate_sha256':digest(aggregate),
            'correlations':'within-method descriptive image-paired; no causal claims; annotation-group dependence',
            'fad':'collection-level only; not used in image correlations'}


def save_report(output, rows, records, statistics, *, mock=False):
    output.mkdir(parents=True,exist_ok=False)
    result,scores=analyze(rows,records,statistics)
    result['measurement_scope']='MOCK, not H1 measured results' if mock else 'saved H1 quality scores'
    atomic(output/'summary.json',result,immutable=True)
    flattened=[]
    for row in rows:
        key=(row['image_id'],row['method'])
        flattened.append({**{k:row[k] for k in ('sample_id','image_id','annotation_group_id','method','audio_sha')},
                          **{m:scores[key].get(m) for m in METRICS}})
    table(output/'per_sample.csv',flattened)
    for name,metrics in [('primary',('MI','PQ')),('supplementary',METRICS[2:])]:
        values=[]
        for metric in metrics:
            for method,item in result['methods'].get(metric,{}).items():
                values.append({'metric':metric,'method':method,'label':LABELS[method],
                               **{k:item[k] for k in ('n','annotation_groups','mean','median','std')},
                               'ci95_low':item['mean_ci95'][0],'ci95_high':item['mean_ci95'][1]})
        table(output/(name+'.csv'),values)
    differences=[]
    for kind in ('paired_differences','family_differences'):
        for metric,pairs in result[kind].items():
            for pair,item in pairs.items():
                differences.append({'comparison_type':kind,'metric':metric,'left_minus_right':pair,
                                    'mean':item['mean'],'ci95_low':item['mean_ci95'][0],
                                    'ci95_high':item['mean_ci95'][1],'n':item['n']})
    table(output/'paired_comparisons.csv',differences)
    text=['# '+('MOCK: no H1 measurements' if mock else 'H1 per-sample quality metrics'),'',
          'MI and PQ are separate learned predictions. No combined score or absolute quality claim.',
          'CE: enjoyment; PC: complexity, not intrinsic quality; CU: usefulness. TA is stored as a raw auxiliary MuQ head, not measured prompt adherence.',
          '95% CIs: annotation-group bootstrap x2000. Multiple comparisons are uncorrected; do not assert definitive ranks.',
          'Single generation seed; CIs do not include new training/generation-seed uncertainty.','',
          '|metric|method|mean|median|SD|mean 95% CI|','|---|---|---:|---:|---:|---|']
    for metric in METRICS:
        for method,item in result['methods'].get(metric,{}).items():
            sd='NA' if item['std'] is None else f'{item["std"]:.5f}'
            text.append(f'|{metric}|{method} {LABELS[method]}|{item["mean"]:.5f}|{item["median"]:.5f}|{sd}|{item["mean_ci95"]}|')
    if result['missing_metrics']:
        text+=['','Not measured: '+', '.join(result['missing_metrics'])+'. No zero/dummy replacement.']
    (output/'report.md').write_text('\n'.join(text)+'\n')
    return result,scores


def report(c, backends, category):
    status=verify(c,backends,category,check_audio=False)
    if status['status']!='complete':
        raise ValueError('Requested scores incomplete; no report or imputation: '+str(status['backends']))
    freeze,manifest=frozen(c)
    rows=selected_rows(manifest,category)
    # Reference reporting has its own method/category and is not pooled with H1
    # method comparisons. Keep the optional raw reference results separate.
    if category!='generated':
        return reference_report(c,backends,rows,freeze)
    root=absolute(c['output'])
    records=[checked(root/'scores'/category/backend/(row['sample_id']+'.json'),freeze['signature'],backend,row)
             for backend in backends for row in rows]
    output=root/'reports'/('analysis_'+uuid.uuid4().hex[:12])
    result,scores=save_report(output,rows,records,c['statistics'])
    provenance=existing_relations(c,rows,scores,output)
    subprocess.run([python_path(c['backends']['audiobox']['python']),'-m','evaluation.h1_quality.plots',
                    str(output)],cwd=absolute('.'),check=True)
    atomic(output/'complete.json',{'status':'complete','freeze_signature':freeze['signature'],
           'existing_metrics':provenance,'files':{str(p.relative_to(output)):digest(p)
                  for p in output.iterdir() if p.is_file()}},immutable=True)
    return {'status':'complete','output':str(output),'model_inferences':0}


def reference_report(c, backends, rows, freeze):
    root=absolute(c['output'])
    output=root/'reports'/('reference_'+uuid.uuid4().hex[:12])
    output.mkdir(parents=True)
    summaries={}
    groups=[r['annotation_group_id'] for r in rows]
    for backend in backends:
        records=[checked(root/'scores/reference'/backend/(r['sample_id']+'.json'),freeze['signature'],backend,r) for r in rows]
        summaries[backend]={m:summary([r['scores'][m] for r in records],groups,
            c['statistics']['bootstrap_repetitions'],c['statistics']['seed']) for m in records[0]['scores']}
    atomic(output/'summary.json',{'category':'reference','quality_ground_truth':False,'summaries':summaries},immutable=True)
    return {'status':'complete','output':str(output),'category':'reference','model_inferences':0}


def mock(c):
    rows=[];records=[]
    rng=np.random.RandomState(12)
    for index in range(12):
        for mindex,method in enumerate(METHODS):
            row={'image_id':f'MOCK_{index:03}','annotation_group_id':f'MOCK_GROUP_{index//3}',
                 'method':method,'sample_id':f'MOCK_{index:03}_{method}','audio_sha':'MOCK_NO_AUDIO'}
            rows.append(row)
            a,b=rng.normal(3+mindex/20,.2,2)
            records.append({'input':row,'scores':{'MI':float((a+b)/2),'MI_window1':float(a),
                             'MI_window2':float(b),'MI_second_minus_first':float(b-a),
                             'PQ':float(rng.normal(6,.3)),'CE':5.,'PC':4.,'CU':6.}})
    root=absolute(c['output'])/'preparation/mock'/uuid.uuid4().hex
    atomic(root/'saved_mock_scores.json',{'rows':rows,'records':records,'not_h1_results':True},immutable=True)
    # Exercise aggregation by loading the saved mock scores, no audio opened.
    saved=read(root/'saved_mock_scores.json')
    result,_=save_report(root/'report',saved['rows'],saved['records'],c['statistics'],mock=True)
    subprocess.run([python_path(c['backends']['audiobox']['python']),'-m','evaluation.h1_quality.plots',
                    str(root/'report')],cwd=absolute('.'),check=True)
    return {'status':'complete','output':str(root),'scope':'saved mock scores only',
            'bootstrap_repetitions':2000,'model_inferences':0}
