"""Backend-specific process. Run only after explicit --execute or synthetic smoke."""
import argparse
from datetime import datetime, timezone
import os
import time
import traceback
import uuid

from .common import absolute, atomic, BACKENDS, config, DEFAULT, digest, read
from .audio import from_array, prepare, synthetic
from .environment import assets, require_idle_gpu
from .pipeline import frozen, selected_rows
from .records import checked, publish, score_values


def now():
    return datetime.now(timezone.utc).isoformat()


def setup(c, backend, device):
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    if device=='cuda':
        require_idle_gpu()
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA not available in dedicated quality environment')
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    torch.set_num_threads(c['runtime']['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    from .adapters import load_model
    start=time.monotonic()
    model=load_model(backend,c['backends'][backend],device)
    print('[H1 quality] model ready',backend,round(time.monotonic()-start,2),'s',flush=True)
    return model,torch


def smoke(c, backend, device):
    assets(c)
    # No input manifest, generation path or H1 audio is opened here.
    wave,rate=synthetic()
    prepared,audit=from_array(wave,rate,c['audio'],backend)
    model,torch=setup(c,backend,device)
    start=time.monotonic()
    scores=model.predict([prepared])[0]
    score_values(backend,scores)
    result={'status':'complete','backend':backend,'source':'synthetic_440_then_880Hz_stereo_20s',
            'h1_audio_inferences':0,'quality_validity_evidence':False,'device':device,
            'scores_for_io_diagnostics_only':scores,'audio':audit,
            'seconds':time.monotonic()-start,
            'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None,
            'cuda_peak_reserved_bytes':torch.cuda.max_memory_reserved() if device=='cuda' else None,
            'model':c['backends'][backend]}
    path=absolute(c['output'])/'preparation/smoke'/backend/(uuid.uuid4().hex+'.json')
    atomic(path,result,immutable=True)
    print('[H1 quality] synthetic smoke complete',backend,str(path),flush=True)
    return result


def evaluate(c, backend, category, batch_size):
    freeze,manifest=frozen(c,validate_assets=True)
    root=absolute(c['output'])
    rows=selected_rows(manifest,category)
    signature=freeze['signature']
    directory=root/'scores'/category/backend
    pending=[]
    for row in rows:
        path=directory/(row['sample_id']+'.json')
        if path.exists():
            checked(path,signature,backend,row,check_audio=True)
        else:
            pending.append(row)
    print('[H1 quality]',backend,'reused',len(rows)-len(pending),'pending',len(pending),'/',len(rows),flush=True)
    if not pending:
        return
    attempt=uuid.uuid4().hex
    attempt_path=root/'attempts'/category/backend/attempt
    operational={'attempt':attempt,'batch_size':batch_size,'started':now(),
                 'device':c['runtime']['device'],'backend':backend,
                 'model_identity':c['backends'][backend],
                 'input_rows':len(rows),'resumed_complete':len(rows)-len(pending)}
    atomic(attempt_path/'started.json',operational,immutable=True)
    model,torch=setup(c,backend,c['runtime']['device'])
    completed=len(rows)-len(pending)
    started=time.monotonic()
    for offset in range(0,len(pending),batch_size):
        batch=pending[offset:offset+batch_size]
        try:
            prepared=[prepare(row,c['audio'],backend) for row in batch]
            scores=model.predict([waves for waves,audit in prepared])
            if len(scores)!=len(batch):
                raise ValueError('Backend returned wrong score count')
            for row,result,(_,audit) in zip(batch,scores,prepared):
                publish(directory/(row['sample_id']+'.json'),signature,backend,row,result,audit,operational)
                completed+=1
            if completed%10 < batch_size or offset==0 or completed==len(rows):
                print(f'[H1 quality {backend}] {completed}/{len(rows)} ({completed/len(rows):.1%}) | new {offset+len(batch)}/{len(pending)} | elapsed {time.monotonic()-started:.1f}s',flush=True)
        except BaseException as exc:
            atomic(attempt_path/'failed.json',{'status':'failed','at':now(),
                   'exception_type':type(exc).__name__,'message':str(exc),
                   'traceback':traceback.format_exc(),'batch_sample_ids':[r['sample_id'] for r in batch],
                   'completed':completed,'missing_scores_not_imputed':True},immutable=True)
            raise
    atomic(attempt_path/'complete.json',{'status':'complete','completed':completed,'at':now(),
          'seconds':time.monotonic()-started,'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
          'cuda_peak_reserved_bytes':torch.cuda.max_memory_reserved()},immutable=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default=DEFAULT)
    p.add_argument('--backend',choices=BACKENDS,required=True)
    p.add_argument('--category',choices=('generated','reference'),default='generated')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--batch-size',type=int)
    a=p.parse_args()
    c=config(a.config)
    if a.smoke:
        if a.execute:
            p.error('--smoke is synthetic-only; do not combine with --execute')
        smoke(c,a.backend,a.device)
    else:
        if not a.execute:
            p.error('Real H1 audio inference requires --execute')
        batch=a.batch_size or c['runtime']['batch_size']
        if batch<1 or batch>16:
            p.error('batch-size must be 1..16')
        evaluate(c,a.backend,a.category,batch)


if __name__=='__main__':
    main()
