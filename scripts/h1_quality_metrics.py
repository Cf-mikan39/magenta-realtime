#!/usr/bin/env python3
"""H1 quality preparation and explicit opt-in scoring; report never infers."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    from evaluation.h1_quality.common import DEFAULT, BACKENDS, config
    from evaluation.h1_quality import pipeline
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=DEFAULT)
    group=p.add_mutually_exclusive_group(required=True)
    for name in ('preflight','dry-run','run','verify','report','smoke','mock'):
        group.add_argument('--'+name,action='store_true')
    p.add_argument('--backend',choices=(*BACKENDS,'both'),default='both')
    p.add_argument('--category',choices=('generated','reference'),default='generated',
                   help='Reference is separate, optional, and never a quality ground truth')
    p.add_argument('--execute',action='store_true',help='Required only for real H1 --run')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--batch-size',type=int)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu',help='Synthetic smoke only; Main uses frozen Config')
    a=p.parse_args()
    if (a.execute or a.resume or a.batch_size is not None) and not a.run:
        p.error('--execute/--resume/--batch-size require --run')
    if a.batch_size is not None and not 1<=a.batch_size<=16:
        p.error('--batch-size must be 1..16')
    if a.device!='cpu' and not a.smoke:
        p.error('--device applies only to synthetic --smoke')
    c=config(a.config)
    backends=BACKENDS if a.backend=='both' else (a.backend,)
    if a.preflight:
        result=pipeline.preflight(c)
    elif a.dry_run:
        result=pipeline.dry_run(c)
    elif a.run:
        result=pipeline.run(c,a.config,backends,a.category,execute=a.execute,
                            resume=a.resume,batch_size=a.batch_size)
    elif a.smoke:
        result=pipeline.smoke(c,a.config,backends,a.device)
    elif a.verify:
        result=pipeline.verify(c,backends,a.category)
    elif a.report:
        from evaluation.h1_quality.report import report
        result=report(c,backends,a.category)
    else:
        from evaluation.h1_quality.report import mock
        result=mock(c)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
    if result.get('status')=='incomplete':
        return 2
    return 0


if __name__=='__main__':
    sys.exit(main())
