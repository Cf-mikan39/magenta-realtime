#!/usr/bin/env python3
"""Offline Validation audit only. Does not import or run neural model adapters."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from evaluation.h3.common import configuration,absolute,checked,read,digest,publish
from evaluation.h3.pipeline import verify_run


def main():
    c=configuration(); root=absolute(c['output']); run=root/'pilot'
    complete=verify_run(run); plan=checked(run/'plan.json')
    result=read(Path(complete['analysis'])/'results.json')
    before=read(root/'h1_protection_before.json')
    for path,sha in before['files'].items():
        if digest(path)!=sha: raise ValueError('H1 protected artifact changed: '+path)
    for path,meta in before['registered_sources'].items():
        stat=Path(path).stat()
        if (stat.st_size,stat.st_mtime_ns)!=(meta['bytes'],meta['mtime_ns']):
            raise ValueError('H1 registered source/asset metadata changed: '+path)
    if (root/'test_images').exists() or (root/'test100').exists() or (root/'gemini_queue').exists():
        raise ValueError('Unexpected Test/Gemini execution artifacts')
    summary={'status':'complete','pilot_completion_sha':digest(run/'complete.json'),
             'methods':plan['methods'],'conditions_per_method':len(plan['jobs']),'total_conditions':len(plan['jobs'])*len(plan['methods']),
             'test_inference':False,'test_images_transformed':False,'gemini_real_requests':0,
             'h1_artifacts_unchanged':True,'h1_registered_source_asset_metadata_unchanged':True,
             'protected_h1_sources_and_assets':len(before['registered_sources']),
             'primary_means':{},'clean_repeat':{},'tag_audit':{},'vlm_h1_clean_inputs':[],
             'direct_h1_clean':result['clean_h1_comparison'],'local_vlm_attempts':{},
             'diagnostic_examples':read(Path(complete['analysis'])/'diagnostic_examples.json'),
             'source_script_sha':digest(__file__)}
    parent=read(absolute(c['h1_registration'])); h1root=absolute(parent['config']['output'])/'pilot'
    for method in plan['methods']:
        records=[r for r in result['records'] if r['method']==method]
        primary=[r for r in records if r['group']=='primary']; repeated=[r for r in records if r['group']=='clean_repeat']
        assert len(primary)==63 and len(repeated)==6
        assert all(0<=r['rvq_flip_rate']<=1 and 0<=r['embedding_jitter']<=2 for r in records)
        summary['primary_means'][method]={k:float(np.mean([r[k] for r in primary])) for k in ['embedding_jitter','rvq_flip_rate','any_flip']}
        summary['clean_repeat'][method]={k:float(max(r[k] for r in repeated)) for k in ['embedding_jitter','rvq_flip_rate']}
        summary['clean_repeat'][method]['bitwise_equal_to_clean']=True
        baseline={j['image']['image_id']:checked(run/'styles'/method/(j['key']+'.json')) for j in plan['jobs'] if j['kind']=='clean'}
        attempts=0
        for job in plan['jobs']:
            raw=checked(run/'raw'/method/(job['key']+'.json')); style=checked(run/'styles'/method/(job['key']+'.json'))
            if job['kind']=='clean_repeat':
                if style['embedding']!=baseline[job['image']['image_id']]['embedding'] or style['rvq6']!=baseline[job['image']['image_id']]['rvq6']:
                    summary['clean_repeat'][method]['bitwise_equal_to_clean']=False
            if method.startswith('V'):
                attempts+=len(raw['item']['provider_response']['attempts'])
                if job['kind']=='clean':
                    old=read(h1root/'conditions'/method/(job['image']['image_id']+'.json'))
                    summary['vlm_h1_clean_inputs'].append({'method':method,'image_id':job['image']['image_id'],
                           'jpeg_sha_equal':old['jpeg_sha256']==raw['item']['jpeg_sha256'],
                           'adopted_tags_equal':old['tags']==raw['item']['tags']})
        if method.startswith('V'):
            summary['local_vlm_attempts'][method]=attempts
            audit=[r for r in result['tag_audit'] if r['method']==method]
            summary['tag_audit'][method]={'first5_applied':sum(r['first5_applied'] for r in audit),
                                        'repeated_fields_outputs':sum(r['repeated_tag_fields']>0 for r in audit),
                                        'unique_tag_count_range':[min(r['unique_tag_count'] for r in audit),max(r['unique_tag_count'] for r in audit)]}
    assert len(summary['direct_h1_clean'])==12 and all(r['embedding_bitwise_equal'] and r['rvq12_equal'] for r in summary['direct_h1_clean'])
    assert all(r['jpeg_sha_equal'] for r in summary['vlm_h1_clean_inputs'])
    publish(root/'validation_summary.json',summary)
    print('Validation audit complete:',root/'validation_summary.json')
    print(summary['primary_means']); print('Clean repeats:',summary['clean_repeat'])


if __name__=='__main__': main()
