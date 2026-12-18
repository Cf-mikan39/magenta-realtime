import json
import os
from pathlib import Path
import queue
import threading
import time
import uuid
import shutil
import importlib.metadata
import numpy as np
from evaluation.h3.common import checked, digest, identity, publish, read, absolute, atomic

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT/'evaluation/h4/config.json'


def config(path=DEFAULT):
    c = read(path)
    if c['schema'] != 'h4_realtime_v1': raise ValueError('Unknown H4 config')
    return c


def parent(c):
    from evaluation.h3.protocol import validate_contract
    p = checked(absolute(c['h3'])/'freeze.json')
    validate_contract(p['contract'])
    return checked_parent(c)


def checked_parent(c):
    r = read(absolute(c['parent']))
    if r['signature'] != identity({k:v for k,v in r.items() if k!='signature'}):
        raise ValueError('H1 registration changed')
    return r


def percentiles(values):
    a = np.asarray(values, float)
    if not len(a): return {'n': 0, 'mean': None, 'p50': None, 'p95': None, 'p99': None, 'min': None, 'max': None}
    if not np.isfinite(a).all(): raise ValueError('Nonfinite measurement')
    return {'n':len(a), 'mean':float(a.mean()), 'p50':float(np.quantile(a,.5)),
            'p95':float(np.quantile(a,.95)), 'p99':float(np.quantile(a,.99)), 'min':float(a.min()), 'max':float(a.max())}


class Events:
    """No synchronous disk writes on the audio thread."""
    def __init__(self, root):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.items = queue.SimpleQueue(); self.trial = None
        self.worker = threading.Thread(target=self._write, daemon=True)
        self.worker.start()
    def emit(self, event, **data):
        row = {'event':event,'t':time.perf_counter(),'trial':self.trial,**data}
        self.items.put(row); return row
    def _write(self):
        with (self.root/'events.jsonl').open('a') as f:
            while True:
                row = self.items.get()
                if row is None: break
                f.write(json.dumps(row, allow_nan=False)+'\n')
                if self.items.empty(): f.flush()
    def close(self):
        self.items.put(None); self.worker.join(20)


def selection(c):
    r = parent(c); out = absolute(c['output']); out.mkdir(parents=True, exist_ok=True)
    candidates = r['dataset']['sets']['pilot']
    h3 = absolute(c['h3'])/'pilot'; p = checked(h3/'plan.json')
    selected = []; tokens = {m:set() for m in c['methods']}; audit = []
    for row in candidates:
        values = {}
        job = next((j for j in p['jobs'] if j['kind']=='clean' and j['image']['image_id']==row['id']), None)
        if job is None: continue
        for m in c['local_methods']:
            values[m] = tuple(checked(h3/'styles'/m/(job['key']+'.json'))['rvq6'])
        hp = absolute(r['config']['output'])/'pilot/conditions'/(row['id']+'_V1_seed0.json')
        if hp.exists(): values['V1'] = tuple(read(hp)['rvq12'][:6])
        distinct = all(t not in tokens[m] for m,t in values.items())
        audit.append({'id':row['id'],'distinct':distinct,'checked_methods':list(values)})
        if not distinct: continue
        assert digest(row['image_path']) == row['image_sha256']
        selected.append(row)
        for m,t in values.items(): tokens[m].add(t)
        if len(selected)==3: break
    if len(selected)!=3: raise ValueError('Need three distinct Validation images; no Test fallback')
    value = {'seed':c['seed'], 'rule':'First three H1 Validation-pilot candidates with pairwise-distinct saved Clean RVQ6 in every available method; no H4 performance selection.',
             'rows':selected,'audit':audit,'gemini_clean_rvq_verified':len(tokens['V1'])==3,
             'source_h1_signature':r['signature'], 'source_h3_pilot_sha':digest(h3/'complete.json')}
    publish(out/'selection.json', value)
    return selected


def manifest(c, folder, extra=None):
    r = checked_parent(c)
    paths = list((ROOT/'evaluation/h4').glob('*.py'))+[ROOT/'evaluation/h4/config.json',ROOT/'evaluation/h4/browser_requirements.txt']
    paths += list((ROOT/'examples/linux_web/h4').glob('*'))
    paths += [ROOT/'scripts/h4_realtime_benchmark.py',ROOT/'scripts/run_h4_realtime_benchmark.sh']
    original = [ROOT/'scripts/jax_realtime_web.py',ROOT/'magenta_rt/realtime_server.py',ROOT/'magenta_rt/visual_session.py',
                ROOT/'magenta_rt/visual_conditioning.py',ROOT/'magenta_rt/style_encoding.py',ROOT/'examples/linux_web/app.js',ROOT/'examples/linux_web/audio-worklet.js']
    from evaluation.h3.common import versions
    from .gpu import GPU
    value = {'created_unix':time.time(), 'run_id':uuid.uuid4().hex,'config':c,
        'h1_signature':r['signature'],'h3_freeze_sha256':digest(absolute(c['h3'])/'freeze.json'),
        'models':r['models'],'generation':r['config']['generation'],'environment':versions(),'gpu':GPU().info(),
        'gpu_env':{k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','XLA_PYTHON_CLIENT_PREALLOCATE','XLA_PYTHON_CLIENT_MEM_FRACTION','XLA_PYTHON_CLIENT_ALLOCATOR']},
        'sources':{str(p):digest(p) for p in paths+original if p.is_file()},
        'clock':'time.perf_counter monotonic seconds; browser RTT offset calibration logged separately',**(extra or {})}
    value['performance_packages']={}
    for name in ['jax','jaxlib','fastapi','uvicorn','websockets']:
        try:value['performance_packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:value['performance_packages'][name]=None
    publish(Path(folder)/'manifest.json',value)
    snapshot=Path(folder)/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for path,sha in value['sources'].items():
        target=snapshot/sha
        if not target.exists():shutil.copyfile(path,target)
    return value
