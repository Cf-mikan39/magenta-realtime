"""Persistent original Torch image encoder and checkpoint; line JSON IPC."""
import contextlib
import json
from pathlib import Path
import sys
import time
import os
import subprocess
import numpy as np
from .common import config, checked_parent, absolute, digest


def checked_shared_device(device,parent_pid):
    if device!='cpu' and not (device=='cuda' or device.startswith('cuda:')):raise ValueError('Invalid device')
    if device.startswith('cuda'):
        if parent_pid!=os.getppid():raise RuntimeError('H4 shared GPU PID must be this worker parent')
        command=Path('/proc')/str(parent_pid)/'cmdline'
        text=command.read_bytes()
        # Shared allocation is only for a server explicitly launched for H4.
        active=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=10)
        pids={int(p.strip()) for p in active.stdout.splitlines() if p.strip()}
        if parent_pid in pids and b'h4_realtime_benchmark.py' not in text:raise RuntimeError('GPU parent is not an H4 server')
        if pids-{os.getpid(),parent_pid}:raise RuntimeError('Unrelated GPU process active; H4 Direct not started')
    return device


def main(method):
    c=config(); r=checked_parent(c); m=r['models']['methods'][method]; start=time.perf_counter()
    import torch
    parent_pid=int(sys.argv[2]) if len(sys.argv)>2 else os.getppid()
    import projection.common
    projection.common.checked_device=lambda device:checked_shared_device(device,parent_pid)
    from projection.encoders import create_encoder,encoder_identity
    from projection.inference import ProjectionPredictor
    from projection.direct_text_training import TextPredictor
    with contextlib.redirect_stdout(sys.stderr):
        if digest(absolute(m['checkpoint']))!=m['sha256']:raise ValueError('Checkpoint changed')
        encoder=create_encoder(m['encoder'],absolute(r['models']['image_weights'][m['encoder']]),r['config']['device'])
        pred=ProjectionPredictor(absolute(m['checkpoint']),r['config']['device']) if m['space']=='musiccoca_audio' else TextPredictor(absolute(m['checkpoint']),r['config']['device'])
        cp=pred.checkpoint if hasattr(pred,'checkpoint') else pred.cp
        if cp['epoch']!=m['epoch'] or encoder_identity(encoder.metadata)!=encoder_identity(cp['image_contract']):raise ValueError('Encoder/checkpoint differs')
    forward=encoder.model.forward; stages={}
    def observed(*args,**kwargs):
        torch.cuda.synchronize(); t=time.perf_counter();value=forward(*args,**kwargs);torch.cuda.synchronize()
        stages['image_encoder_ms']=(time.perf_counter()-t)*1000;return value
    encoder.model.forward=observed
    print(json.dumps({'ready':True,'load_ms':(time.perf_counter()-start)*1000,'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'shared_gpu_allowed_parent_pid':parent_pid,'encoder':encoder.metadata}),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        try:
            stages.clear();torch.cuda.synchronize();t=time.perf_counter()
            x=encoder.encode([request['path']]);torch.cuda.synchronize();encoded=(time.perf_counter()-t)*1000
            stages['image_preprocess_transfer_and_postprocess_ms']=max(0,encoded-stages['image_encoder_ms'])
            t=time.perf_counter();z=pred.predict_features(x,encoder.metadata)[0] if m['space']=='musiccoca_audio' else pred.predict(x)[0]
            torch.cuda.synchronize();stages['projection_ms']=(time.perf_counter()-t)*1000
            print(json.dumps({'value':np.asarray(z).tolist(),'space':m['space'],'stages':stages,'status':'complete'}),flush=True)
        except Exception as e:print(json.dumps({'status':'failed','exception_type':type(e).__name__}),flush=True)


if __name__=='__main__': main(sys.argv[1])
