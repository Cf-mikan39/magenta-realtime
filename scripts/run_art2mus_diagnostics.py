"""Run the independent AGENTS10 diagnostics, preserving every stage's log."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

REPO=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('outputs/projection/art2mus_diagnostics_01'))
    args=p.parse_args()
    os.chdir(REPO)
    root=args.root.resolve()
    if root.exists():
        p.error('New experiment directory required; existing runs are immutable')
    proj=REPO.parent/'.venv-projection/bin/python'
    mrt=REPO.parent/'.venv/bin/python'
    plot=REPO.parent/'.venv-diagnostics-plot/bin/python'
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'4',
         'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','WANDB_MODE':'disabled',
         'PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':'/tmp/mrt2-diagnostics-matplotlib'}
    stages=[]
    def run(name,python,phase,*extra):
        command=[str(python),'-B','scripts/art2mus_diagnostics.py',phase,'--root',str(root),*extra]
        print('START',name,flush=True)
        started=time.perf_counter()
        with tempfile.TemporaryFile(mode='w+') as f:
            result=subprocess.run(command,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT)
            f.seek(0)
            log=f.read()
        print(log,flush=True)
        record={'name':name,'command':command,'cwd':str(REPO),'environment':{
            k:env[k] for k in ('CUDA_VISIBLE_DEVICES','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','WANDB_MODE','MPLCONFIGDIR')},
            'seconds':time.perf_counter()-started,'returncode':result.returncode}
        if root.exists():
            logs=root/'stages';logs.mkdir(exist_ok=True)
            with (logs/(name+'.log')).open('x') as f:
                f.write(log)
            with (logs/(name+'.json')).open('x') as f:
                json.dump(record,f,indent=2)
        stages.append(record)
        if result.returncode:
            raise SystemExit(f'Stage failed: {name}; no automatic overwrite/retry')
    run('prepare',proj,'prepare')
    for encoder in ('clip','imagebind'):
        run(encoder+'_lr0.0001',proj,'overfit','--encoder',encoder)
    # A narrowly scoped optimizer check, only if the initial run fails the rough
    # memorization target. This is a new initialization/run, never a continuation.
    for encoder in ('clip','imagebind'):
        metrics=json.loads((root/'overfit'/f'{encoder}_lr0.0001'/'metrics.json').read_text())
        if metrics['cosine'] < .95:
            with (root/f'{encoder}_lr_comparison_reason.json').open('x') as f:
                json.dump({'initial_final_cosine':metrics['cosine'],
                           'reason':'1e-4 has not reached diagnostic memorization target within 500 full-batch optimizer steps; check optimization using 1e-3, same architecture/loss/seed and fresh initialization',
                           'comparison_learning_rate':.001},f,indent=2)
            run(encoder+'_lr0.001',proj,'overfit','--encoder',encoder,'--learning-rate','0.001')
    run('windows',proj,'windows')
    run('rvq',mrt,'rvq')
    run('plots',plot,'plots')
    run('audit',proj,'audit')
    with (root/'execution.json').open('x') as f:
        json.dump({'status':'complete','stages':stages,'tracking':'disabled',
                   'test_arrays_read':0},f,indent=2)
    print('COMPLETE',root,flush=True)


if __name__=='__main__':
    main()
