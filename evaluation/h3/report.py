"""Saved style records only; group bootstrap avoids perturbation pseudoreplication."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import numpy as np
from .common import checked, publish, atomic, digest, identity, absolute, read
from .metrics import changes


def worker(run):
    from .protocol import validate_contract
    from .common import versions
    plan=checked(Path(run)/'plan.json'); validate_contract(plan['contract'])
    if versions()!=plan['contract']['environments']['report']: raise ValueError('Report environment differs')
    out=aggregate(run)
    publish(Path(run)/'report_stage.json',{'analysis':str(out),'results_sha':digest(out/'results.json')})


def bootstrap(rows, field, repeats, seed):
    # Each cell has one measurement per original image. Cluster siblings.
    by=defaultdict(list)
    for row in rows: by[row['group_id']].append(row[field])
    keys=sorted(by); rng=np.random.default_rng(seed)
    values=np.asarray([row[field] for row in rows],float)
    if not np.isfinite(values).all(): raise ValueError('Nonfinite metric; no zero imputation')
    sums=np.array([sum(by[k]) for k in keys]); counts=np.array([len(by[k]) for k in keys])
    idx=rng.integers(0,len(keys),(repeats,len(keys)))
    samples=sums[idx].sum(1)/counts[idx].sum(1)
    return {'mean':float(values.mean()),'median':float(np.median(values)),'std':float(values.std()),
            'images':len(rows),'groups':len(keys),'ci95':np.quantile(samples,[.025,.975]).tolist(),
            'pilot_warning':len(keys)<20}


def aggregate(run):
    run=Path(run); plan=checked(run/'plan.json'); c=plan['contract']['config']
    records=[]; raw_audit=[]; clean_h1=[]
    styles={}
    for method in plan['methods']:
        styles[method]={}
        for job in plan['jobs']:
            path=run/'styles'/method/(job['key']+'.json'); row=checked(path)
            if row['job']!=job or row['method']!=method or row['raw_sha256']!=digest(run/'raw'/method/(job['key']+'.json')):
                raise ValueError('Style parent or job changed')
            styles[method][job['key']]=row
        baseline={j['image']['image_id']:styles[method][j['key']] for j in plan['jobs'] if j['kind']=='clean'}
        for job in plan['jobs']:
            row=styles[method][job['key']]; im=job['image']
            if job['kind']=='clean':
                if plan['mode']=='pilot' and method.startswith('D'):
                    r=read(absolute(c['h1_registration'])); root=absolute(r['config']['output'])/'pilot'
                    path=root/'conditions'/(im['image_id']+'_'+method+'_seed0.json')
                    old=read(path)
                    z=np.asarray(row['embedding'],np.float32); ref=np.asarray(old['value'],np.float32)
                    exact=bool(np.array_equal(z,ref)); tokens=row['rvq12']==old['rvq12']
                    clean_h1.append({'image_id':im['image_id'],'method':method,'embedding_bitwise_equal':exact,
                                     'embedding_max_abs_difference':float(np.max(abs(z-ref))),'rvq12_equal':tokens})
                    if not np.allclose(z,ref,rtol=1e-5,atol=1e-6) or not tokens:
                        raise ValueError('Direct Clean differs from saved H1 condition')
                continue
            base=baseline[im['image_id']]
            value=changes(base,row)
            group='clean_repeat' if job['kind']=='clean_repeat' else 'primary' if im['augmentation'] in c['primary'] else 'auxiliary'
            records.append({'image_id':im['image_id'],'group_id':im['group_id'],'method':method,
                            'augmentation':im['augmentation'],'severity':im['severity'],'repeat':job['repeat'],
                            'group':group,**value})
        for row in styles[method].values():
            if row['raw_tag_audit']:
                raw_audit.append({'method':method,'image_id':row['job']['image']['image_id'],
                                  'augmentation':row['job']['image']['augmentation'],'repeat':row['job']['repeat'],**row['raw_tag_audit']})
    cells=defaultdict(list)
    for row in records: cells[row['method'],row['group'],row['augmentation'],row['severity']].append(row)
    statistics=[]
    fields=['embedding_jitter','rvq_flip_rate','any_flip','rvq_exact_match','embedding_l2','norm_ratio','norm_difference',
            'reconstruction6_jitter','reconstruction6_l2','tag_jaccard','tag_set_exact','tag_order_exact']
    for key,rows in cells.items():
        # Clean repeat samples are first averaged WITHIN original image.
        grouped=defaultdict(list)
        for row in rows: grouped[row['image_id']].append(row)
        averaged=[rs[0] | {f:float(np.mean([r[f] for r in rs])) for f in fields if f in rs[0]} for rs in grouped.values()]
        statistics.append({'method':key[0],'group':key[1],'augmentation':key[2],'severity':key[3],
                           'metrics':{f:bootstrap(averaged,f,c['statistics']['bootstrap_repeats'],c['statistics']['seed']) for f in fields if f in averaged[0]}})
    # Paired differences only within matched image/corruption/severity cells.
    paired=[]
    import itertools
    lookup={(r['method'],r['image_id'],r['augmentation'],r['severity'],r['repeat']):r for r in records}
    for a,b in itertools.combinations(plan['methods'],2):
        matched=defaultdict(list)
        for row in records:
            if row['method']!=a: continue
            other=lookup.get((b,row['image_id'],row['augmentation'],row['severity'],row['repeat']))
            if other is None: raise ValueError('Paired methods use different inputs')
            if row['group']=='clean_repeat': continue
            matched[row['group'],row['augmentation'],row['severity']].append(row | {f:row[f]-other[f] for f in ['embedding_jitter','rvq_flip_rate']})
        for key,rs in matched.items():
            paired.append({'pair':a+'-'+b,'group':key[0],'augmentation':key[1],'severity':key[2],
                           'metrics':{f:bootstrap(rs,f,c['statistics']['bootstrap_repeats'],c['statistics']['seed']) for f in ['embedding_jitter','rvq_flip_rate']}})
    index=1
    while (run/('analysis_'+str(index).zfill(3))).exists(): index+=1
    out=run/('analysis_'+str(index).zfill(3))
    out.mkdir()
    atomic(out/'results.json',{'status':'complete','contract_fingerprint':plan['contract']['fingerprint'],
           'mode':plan['mode'],'methods':plan['methods'],'statistics':statistics,'paired_differences':paired,
           'records':records,'tag_audit':raw_audit,'clean_h1_comparison':clean_h1,
           'meaning':'Static perturbation robustness, not musical quality or continuous temporal stability',
           'ci_warning':'Unadjusted group bootstrap; tiny Validation counts do not support method rankings'})
    with (out/'per_image.csv').open('w') as f:
        keys=list(dict.fromkeys(k for r in records for k in r)); writer=csv.DictWriter(f,keys); writer.writeheader(); writer.writerows(records)
    os.environ.setdefault('MPLCONFIGDIR','/tmp/h3_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for field in ['embedding_jitter','rvq_flip_rate']:
        fig,axes=plt.subplots(1,3,figsize=(17,6),squeeze=False,layout='constrained')
        for ax,severity in zip(axes[0],c['severities']):
            matrix=np.array([[next(s['metrics'][field]['mean'] for s in statistics if s['method']==m and s['augmentation']==aug and s['severity']==severity)
                              for aug in c['primary']] for m in plan['methods']])
            img=ax.imshow(matrix,aspect='auto',vmin=0,vmax=1 if field=='rvq_flip_rate' else max(.01,max(s['metrics'][field]['mean'] for s in statistics if s['group']=='primary')))
            ax.set_xticks(range(7),c['primary'],rotation=70,ha='right'); ax.set_yticks(range(len(plan['methods'])),plan['methods']); ax.set_title('Severity '+str(severity))
            fig.colorbar(img,ax=ax)
        fig.suptitle('H3 '+plan['mode']+' / '+field+' / image-level means; small Pilot, no ranking conclusion')
        fig.savefig(out/(field+'.svg')); fig.savefig(out/(field+'.png'),dpi=130); plt.close(fig)
    # Representative quantization thresholds / tag changes (no selection for training).
    examples={'tags_changed_rvq_unchanged':sorted([r for r in records if r.get('tag_set_exact')==0 and r['rvq_flip_rate']==0],key=lambda r:r['embedding_jitter'])[:8],
              'small_jitter_rvq_changed':sorted([r for r in records if r['any_flip']],key=lambda r:r['embedding_jitter'])[:8]}
    atomic(out/'diagnostic_examples.json',examples)
    lines=['# H3 '+plan['mode']+' static robustness', '',
           'Saved style conditions only. No MRT2 music. Gemini absent unless listed. Unadjusted cluster bootstrap; tiny Pilot CIs are diagnostic.', '',
           '|Method|Primary mean jitter|Primary mean flip rate|Clean repeat jitter|Clean repeat flip rate|', '|---|---:|---:|---:|---:|']
    for m in plan['methods']:
        a=[r for r in records if r['method']==m and r['group']=='primary']; b=[r for r in records if r['method']==m and r['group']=='clean_repeat']
        lines.append('|'+m+'|'+ '|'.join([f'{np.mean([r[f] for r in rows]):.6f}' if rows else 'not run' for rows in [a,b] for f in ['embedding_jitter','rvq_flip_rate']])+'|')
    lines+=['','Supplementary conditions can change semantic mood; small jitter is not always desirable.',
            'Clean repeat results derive from distinct raw request namespaces, never a cache hit presented as a new trial.',
            'Exact input/model/source contracts: ../plan.json. Full cells, paired CIs and audit: results.json.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return out
