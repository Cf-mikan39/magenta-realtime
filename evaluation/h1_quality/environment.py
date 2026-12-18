"""Immutable asset/environment checks; no network or model inference."""
import json
import importlib.metadata
import os
from pathlib import Path
import subprocess
from .common import absolute, digest, read, python_path


def environment(python):
    code='import importlib.metadata as m,json,sys; print(json.dumps({"python":sys.version,"packages":sorted((d.metadata["Name"].lower(),d.version) for d in m.distributions())}))'
    return json.loads(subprocess.check_output([python,'-c',code],text=True,timeout=60))


def assets(c):
    lock=read(absolute(c['asset_lock']))
    expected=dict(lock['environments']['audiobox']['packages'])
    for name in ('numpy','scipy','soundfile'):
        if importlib.metadata.version(name)!=expected[name]:
            raise ValueError('Preprocessing library mismatch; use scripts/run_h1_quality_metrics.sh: '+name)
    model_by={m['repo_id']:m for m in lock['models']}
    for backend,spec in c['backends'].items():
        model=model_by[spec['repo_id']]
        checkpoint=str(absolute(spec['checkpoint']))
        if (spec['revision']!=model['revision'] or
            absolute(spec['checkpoint']).parent!=absolute(model['path']) or
            spec['checkpoint_sha256']!=lock['files'].get(checkpoint)):
            raise ValueError('Backend specification differs from pinned assets: '+backend)
        repository=next(r for r in lock['repositories'] if r['name']==('MuQ-Eval' if backend=='muq' else 'audiobox-aesthetics'))
        if (spec['source_commit']!=repository['commit'] or
            absolute(spec['source_directory'])!=absolute(repository['license_file']).parent):
            raise ValueError('Official implementation/commit mismatch: '+backend)
        if backend=='muq':
            encoder=model_by[spec['encoder_repo_id']]
            if (spec['encoder_revision']!=encoder['revision'] or
                absolute(spec['encoder_directory'])!=absolute(encoder['path']) or
                any(str(absolute(spec[k])) not in lock['files'] for k in ('base_config','model_config'))):
                raise ValueError('MuQ encoder/config differs from pinned A1')
        elif absolute(spec['model_directory'])!=absolute(model['path']):
            raise ValueError('Audiobox model directory differs from pin')
    for path,sha in lock['files'].items():
        if digest(absolute(path))!=sha:
            raise ValueError('Pinned quality asset/source changed: '+path)
    for backend,spec in c['backends'].items():
        actual=environment(python_path(spec['python']))
        if actual!=lock['environments'][backend]:
            raise ValueError('Quality environment changed: '+backend)
    return {'status':'ready','asset_lock_sha256':digest(absolute(c['asset_lock'])),
            'model_revisions':{k:v['revision'] for k,v in c['backends'].items()},
            'pinned_files':len(lock['files']),'environments':list(lock['environments'])}


def require_idle_gpu():
    # Includes H3/H4 waiting on a provider: they may allocate the GPU later.
    blocked=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit() or int(path.name)==os.getpid():
            continue
        try:
            args=(path/'cmdline').read_bytes().decode(errors='replace').split('\0')
        except (OSError,PermissionError):
            continue
        names=[Path(arg).name for arg in args if arg and not arg.startswith('-')]
        if any((name.startswith(('run_h3_','run_h4_')) and name.endswith('.sh')) or
               (('h3_stability' in name or 'h4_realtime' in name) and name.endswith('.py'))
               for name in names):
            blocked.append(path.name)
    if blocked:
        raise RuntimeError('H3/H4 process active; do not overlap quality GPU inference: PIDs '+','.join(blocked))
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                          capture_output=True,text=True,check=True,timeout=20)
    pids={int(v.strip()) for v in result.stdout.splitlines() if v.strip()}
    if pids-{os.getpid()}:
        raise RuntimeError('Other GPU processes active: '+','.join(map(str,sorted(pids-{os.getpid()}))))
