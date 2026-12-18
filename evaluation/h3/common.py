"""H3 immutable JSON artifacts and contracts; never writes into H1."""
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from evaluation.h1.common import ROOT, METHODS, absolute, atomic, digest, identity, read, python_path

DEFAULT = ROOT / 'evaluation/h3/configs/stability.json'


def configuration(path=DEFAULT):
    c = read(absolute(path))
    if c['schema'] != 'h3_stability_v1' or c['severities'] != [1, 3, 5]:
        raise ValueError('Unsupported H3 schema/severities')
    if c['parameter_source'] != 'paper_table29':
        raise ValueError('H3 adopts the reviewed paper Table29 parameters')
    if len(c['primary']) != 7 or len(c['auxiliary']) != 17 or len(set(c['primary'] + c['auxiliary'])) != 24:
        raise ValueError('Expected disjoint primary7 + auxiliary17')
    root = absolute(c['output'])
    if root.parent != ROOT / 'outputs/evaluation' or not root.name.startswith('h3_'):
        raise ValueError('H3 output must be a separate outputs/evaluation/h3_* root')
    if c['test_initial_images'] != 100 or not 1 <= c['test_auxiliary_images'] <= 20:
        raise ValueError('Review Test subset sizes before use')
    return c


def h1(c):
    r = read(absolute(c['h1_registration']))
    if r['signature'] != identity({k: v for k, v in r.items() if k != 'signature'}):
        raise ValueError('Original H1 registration fingerprint mismatch')
    # Preserve the complete original source/asset contract. Check small source
    # files here; selected model loaders additionally verify their actual assets.
    for path, sha in r['sources'].items():
        if Path(path).suffix in ('.py', '.json', '.sh', '.js', '.html', '.css') and digest(path) != sha:
            raise ValueError('H1 registered source changed: ' + path)
    return r


def versions():
    result = {'python': sys.version, 'executable': os.path.abspath(sys.executable)}
    for name in ['numpy', 'Pillow', 'scipy', 'torch', 'torchvision', 'transformers', 'ai-edge-litert', 'httpx', 'google-genai', 'imagebind']:
        try: result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: result[name] = None
    return result


def seal(value):
    # Canonical JSON types make tuples/enums compare identically after resume.
    value = json.loads(json.dumps(value, allow_nan=False))
    return value | {'fingerprint': identity(value)}


def checked(path):
    value = read(path)
    if value.get('fingerprint') != identity({k: v for k, v in value.items() if k != 'fingerprint'}):
        raise ValueError('Artifact fingerprint mismatch: ' + str(path))
    return value


def publish(path, value):
    """Exact reuse or new artifact; never silently overwrite an existing result."""
    path = Path(path)
    value = seal(value)
    if path.exists():
        if checked(path) != value:
            raise ValueError('Existing artifact differs; preserve and use a new H3 output: ' + str(path))
        return
    atomic(path, value)


def safe_name(value):
    if Path(value).name != value or value in ('', '.', '..'):
        raise ValueError('Expected a plain image ID/name')
    return value
