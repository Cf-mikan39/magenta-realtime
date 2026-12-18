import json
import os
from pathlib import Path
import tempfile
import numpy as np
from projection.direct_text_data import read,save,digest,identity,array,table

ROOT=Path(__file__).resolve().parents[2]
METHODS=('V1','V2','V3','D1','D2','D3','D4')

def absolute(p):return (ROOT/Path(p).expanduser()).resolve()
def python_path(p):return os.path.abspath(ROOT/Path(p).expanduser())
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);name=f.name
    os.replace(name,path)
def stats(a):
    a=np.asarray(a,np.float64)
    return {k:float(f(a)) for k,f in [('mean',np.mean),('median',np.median),('std',np.std),('min',np.min),('max',np.max),('p05',lambda x:np.percentile(x,5)),('p95',lambda x:np.percentile(x,95))]} if a.size else None
def unit(a):
    a=np.asarray(a,np.float64);n=np.linalg.norm(a,axis=-1,keepdims=True)
    if not np.isfinite(a).all() or (n<=1e-12).any():raise ValueError('Nonfinite/zero embedding')
    return a/n
def verify_files(root,files):
    root=Path(root).resolve()
    for p,sha in files.items():
        f=(root/p).resolve()
        if root not in f.parents or digest(f)!=sha:raise ValueError('Artifact SHA/path mismatch: '+str(p))
