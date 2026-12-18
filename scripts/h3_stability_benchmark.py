#!/usr/bin/env python3
"""H3 image-to-style static robustness; no arguments means read-only preflight."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    from evaluation.h3.common import DEFAULT, configuration, h1, absolute, versions
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    for key in ['preflight','mock-test','generate-images','audit-augmentations','run-pilot','select-test','freeze','run-test','verify','aggregate','inspect-environment']:
        group.add_argument('--'+key,action='store_true')
    group.add_argument('--worker',choices=['direct_clip','direct_imagebind','vlm_V2','vlm_V3','style','report'])
    parser.add_argument('--config',default=str(DEFAULT))
    parser.add_argument('--dry-run',action='store_true',help='Show inference plan, or combine with --generate-images for image-only planning')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--allow-test',action='store_true')
    parser.add_argument('--allow-gemini',action='store_true')
    parser.add_argument('--max-gemini-requests',type=int)
    parser.add_argument('--mode',choices=['pilot','test'],default='test')
    parser.add_argument('--methods',help='Comma-separated explicit methods; Pilot defaults local six, Test all seven')
    parser.add_argument('--extend-to',type=int)
    parser.add_argument('--run-root',type=Path)
    parser.add_argument('--image',type=Path)
    parser.add_argument('--image-id')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--group',choices=['all','primary','auxiliary','adopted'],default='all')
    parser.add_argument('--augmentations',help='Comma-separated names')
    parser.add_argument('--severities',help='Comma-separated 1,3,5')
    parser.add_argument('--seed',type=int,help='Standalone image generation only')
    a=parser.parse_args()
    if a.inspect_environment:
        print(json.dumps(versions())); return
    if a.mock_test:
        import unittest
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_h3*.py'))
        if not result.wasSuccessful(): raise SystemExit(1)
        return
    c=configuration(a.config)
    if a.seed is not None:
        if not a.generate_images: parser.error('--seed is only for standalone image generation')
        c['seed']=a.seed
    if a.worker:
        if a.dry_run: parser.error('Internal workers do not support --dry-run; use the public plan command')
        if not a.execute or a.run_root is None: parser.error('Worker requires --execute --run-root')
        from evaluation.h3.adapters import direct_worker,vlm_worker,style_worker
        if a.worker.startswith('direct_'): direct_worker(a.run_root,a.worker.removeprefix('direct_'))
        elif a.worker.startswith('vlm_'): vlm_worker(a.run_root,a.worker.removeprefix('vlm_'))
        elif a.worker=='style': style_worker(a.run_root)
        else:
            from evaluation.h3.report import worker
            worker(a.run_root)
        return
    from evaluation.h3.pipeline import LOCAL, dry_run, run, verify_run
    from evaluation.h3.common import METHODS, publish, digest, identity
    chosen_mode='pilot' if a.run_pilot else 'test' if a.run_test else a.mode
    methods=a.methods.split(',') if a.methods else (list(METHODS) if a.run_test or chosen_mode=='test' and a.dry_run else LOCAL)
    if a.dry_run and not a.generate_images:
        print(json.dumps(dry_run(c,chosen_mode,methods,a.extend_to),ensure_ascii=False,indent=2)); return
    if a.generate_images:
        from evaluation.h3.images import generate,gallery
        from evaluation.h3.augmentations.adapter import conditions
        r=h1(c); row=next(iter(r['dataset']['sets']['pilot']))
        if a.image:
            path=a.image.resolve()
            if str(path) in {v['image_path'] for v in r['dataset']['sets']['main']} and not (a.dry_run or a.allow_test and a.execute):
                raise ValueError('Test image transformation requires --execute --allow-test')
            row={'id':a.image_id or path.stem,'image_path':str(path),'image_sha256':None if a.dry_run else digest(path),'split':'custom','group_id':a.image_id or path.stem}
        requested=conditions(c,a.group,a.augmentations.split(',') if a.augmentations else None,
                             [int(v) for v in a.severities.split(',')] if a.severities else None)
        folder=a.output.resolve() if a.output else absolute(c['output'])/'augmentation_audit'
        if not folder.is_relative_to(ROOT/'outputs/evaluation') or not folder.name.startswith('h3_') and folder!=absolute(c['output'])/'augmentation_audit':
            raise ValueError('Use a separate outputs/evaluation/h3_* destination')
        print(json.dumps({'conditions_including_clean':len(requested),'output':str(folder),'real_model_inference':False}),flush=True)
        if a.dry_run: return
        rows=generate(c,[row],requested,folder); gallery(rows,folder/'index.html')
        publish(folder/'manifest.json',{'records':rows,'count':len(rows),'models_used':False})
        print('Images verified/generated:',len(rows)); return
    if a.audit_augmentations:
        from evaluation.h3.audit import augmentation_audit
        r=augmentation_audit(c); print(json.dumps({k:r[k] for k in ['status','corrupted_conditions','augmentation_types','test_images_decoded']})); return
    if a.select_test:
        from evaluation.h3.data import selection
        rows=selection(c,h1(c)); print(json.dumps({'permutation':len(rows),'initial_count':100,'test_decoded':0})); return
    if a.freeze:
        from evaluation.h3.protocol import freeze
        print(json.dumps(freeze(c),ensure_ascii=False,indent=2)); return
    if a.verify:
        if not a.run_root: parser.error('--verify requires --run-root')
        r=verify_run(a.run_root); print(json.dumps({'status':r['status'],'methods':r['methods'],'jobs_per_method':r['jobs_per_method']})); return
    if a.aggregate:
        if not a.run_root: parser.error('--aggregate requires --run-root')
        from evaluation.h3.pipeline import launch
        launch(c['python_report'],a.run_root,'report',a.config); return
    if a.run_pilot or a.run_test:
        r=run(c,a.config,'test' if a.run_test else 'pilot',methods,execute=a.execute,allow_test=a.allow_test,
              allow_gemini=a.allow_gemini,request_cap=a.max_gemini_requests,extend_to=a.extend_to)
        print(json.dumps({'status':r['status'],'methods':r['methods'],'analysis':r['analysis']})); return
    from evaluation.h3.protocol import contract
    p=contract(c)
    print(json.dumps({'status':'ready_for_validation','contract_fingerprint':p['fingerprint'],'h1_parent':p['h1_signature'],
          'upstream_commit':c['upstream_commit'],'all_corruptions':len(p['catalogue']),'models_loaded':False,
          'dry_run_pilot':dry_run(c,'pilot',LOCAL),'dry_run_test':dry_run(c,'test',list(METHODS)),
          'gemini_real_validation':'not executed per user instruction'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    try: main()
    except Exception as e:
        # Do not echo exception bodies from SDK/HTTP libraries.
        if isinstance(e,(ValueError,FileNotFoundError,RuntimeError,BlockingIOError)):
            print(type(e).__name__+': '+str(e),file=sys.stderr)
        else:
            print('H3 failed: '+type(e).__name__+'; inspect worker log',file=sys.stderr)
        raise SystemExit(1)
