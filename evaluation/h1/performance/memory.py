"""Driver sampling without torch/JAX imports, synchronization, or model hooks."""
import csv
from collections import Counter
import io
import json
import math
from pathlib import Path
import subprocess
import time
import urllib.request
from urllib.parse import urlsplit


def query(fields, group, timeout):
    args = ['nvidia-smi', '--query-' + group + '=' + ','.join(fields), '--format=csv,noheader,nounits']
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError('nvidia-smi query failed: ' + group)
    return [dict(zip(fields, [s.strip() for s in row])) for row in csv.reader(io.StringIO(r.stdout)) if row]


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) and v >= 0 else None
    except (TypeError, ValueError):
        return None


def proc_role(pid):
    """Never retain raw argv/environment: those may contain credentials."""
    try:
        args = Path('/proc', str(pid), 'cmdline').read_bytes().decode(errors='replace').split('\0')
        tail = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        parent = int(tail[1])
    except (OSError, ValueError, IndexError):
        return {'pid': pid, 'ppid': None, 'role': 'unavailable', 'method': None}
    role, method = 'other', None
    if any(Path(a).name == 'h1_multimodal_benchmark.py' for a in args):
        role = args[args.index('--worker') + 1] if '--worker' in args and args.index('--worker') + 1 < len(args) else 'orchestrator'
        if '--method' in args and args.index('--method') + 1 < len(args):
            candidate = args[args.index('--method') + 1]
            method = candidate if candidate in ('V1','V2','V3','D1','D2','D3','D4') else None
    elif args and ('ollama' in Path(args[0]).name or any('ollama' in a and 'runner' in a for a in args[:2])):
        role = 'ollama_runner' if 'runner' in args or 'runner' in Path(args[0]).name else 'ollama_server'
    return {'pid': pid, 'ppid': parent, 'role': role, 'method': method}


def descendants(root_pid):
    if root_pid is None:
        return set(), []
    info = []
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            # Read PPID without recording unrelated command lines.
            try:
                tail = (p / 'stat').read_text().rsplit(')', 1)[1].split()
                info.append((int(p.name), int(tail[1])))
            except (OSError, ValueError, IndexError):
                pass
    tree = {root_pid}
    while True:
        expanded = tree | {pid for pid, parent in info if parent in tree}
        if expanded == tree:
            break
        tree = expanded
    roles = [proc_role(pid) for pid in sorted(tree)]
    return tree, roles


def ollama_ps(host, timeout):
    parsed = urlsplit(host)
    if parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1','localhost','::1') or parsed.username or parsed.password:
        raise ValueError('Memory monitor supports loopback Ollama only')
    with urllib.request.urlopen(host.rstrip('/') + '/api/ps', timeout=timeout) as r:
        value = json.load(r)
    return [{'model': v.get('name', v.get('model')), 'digest': v.get('digest'),
             'size_vram_bytes': v.get('size_vram'), 'size_bytes': v.get('size'),
             'meaning': 'Ollama reported placement/model VRAM, not torch allocated/reserved or a driver process peak'}
            for v in value.get('models', [])]


def sample(config, root_pid=None, host=None):
    start = time.perf_counter_ns()
    cpu_start = time.thread_time_ns()
    result = {'monotonic_ns': start, 'method': 'nvidia-smi/NVML driver query',
              'requested_interval_seconds': config['sample_interval_seconds'], 'gpus': None, 'processes': None,
              'active_workers': [], 'ollama_models': None, 'errors': [],
              'limitations': ['Sampled lower bound on peak; short peaks may be missed',
                             'Device-wide memory includes unrelated processes; compute-process table excludes graphics allocations',
                             'No post-load boundary or torch allocated/reserved is observable externally']}
    tree, result['active_workers'] = descendants(root_pid)
    try:
        rows = query(('index','uuid','name','memory.total','memory.used'), 'gpu', config['query_timeout_seconds'])
        result['gpus'] = [{'index': int(v['index']), 'uuid': v['uuid'], 'name': v['name'],
                           'total_mib': number(v['memory.total']), 'used_mib': number(v['memory.used'])} for v in rows]
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        result['errors'].append({'scope': 'gpu', 'type': type(exc).__name__})
    try:
        rows = query(('pid','gpu_uuid','process_name','used_gpu_memory'), 'compute-apps', config['query_timeout_seconds'])
        result['processes'] = []
        for v in rows:
            pid = int(v['pid'])
            result['processes'].append({**proc_role(pid), 'gpu_uuid': v['gpu_uuid'],
                'used_mib': number(v['used_gpu_memory']), 'is_child_tree': pid in tree,
                'executable_basename': Path(v['process_name']).name})
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        result['processes'] = None
        result['errors'].append({'scope': 'compute_processes', 'type': type(exc).__name__})
    if host and config['ollama_ps_enabled']:
        try:
            result['ollama_models'] = ollama_ps(host, config['query_timeout_seconds'])
        except Exception as exc:
            result['errors'].append({'scope': 'ollama_ps_read_only', 'type': type(exc).__name__})
    result['collection_seconds'] = (time.perf_counter_ns() - start) / 1e9
    result['collector_thread_cpu_seconds'] = (time.thread_time_ns() - cpu_start) / 1e9
    return result


def summarize(samples):
    gpu, stages, models, ollama_processes = {}, {}, {}, {}
    for s in samples:
        for g in s.get('gpus') or []:
            if g['used_mib'] is not None:
                gpu.setdefault(g['uuid'], {'name': g['name'], 'used_mib': []})['used_mib'].append(g['used_mib'])
        for p in s.get('processes') or []:
            if p['used_mib'] is None:
                continue
            if p['role'] in ('ollama_runner','ollama_server'):
                ollama_processes.setdefault((p['pid'],p['gpu_uuid']),[]).append(p['used_mib'])
            if not p['is_child_tree']:
                continue
            key = (p['role'], p['method'], p['pid'], p['gpu_uuid'])
            stages.setdefault(key, []).append(p['used_mib'])
        for m in s.get('ollama_models') or []:
            if m['size_vram_bytes'] is not None:
                models.setdefault(m['model'], []).append(m['size_vram_bytes'])
    return {'samples': len(samples),
            'gpu_device_wide': {k: {'name': v['name'], 'sampled_peak_used_mib': max(v['used_mib']),
                                   'first_observed_used_mib': v['used_mib'][0], 'last_observed_used_mib': v['used_mib'][-1],
                                   'scope': 'device-wide, includes other processes'} for k, v in gpu.items()},
            'worker_processes': [{'role': k[0], 'method': k[1], 'pid': k[2], 'gpu_uuid': k[3],
                                  'sampled_peak_used_mib': max(v), 'first_observed_used_mib': v[0], 'last_observed_used_mib': v[-1],
                                  'scope': 'whole process across observed stage; not per-module or per-image'} for k, v in stages.items()],
            'ollama_models': {k: {'sampled_peak_reported_model_vram_bytes': max(v), 'scope': 'shared server model residency, possible other clients'} for k, v in models.items()},
            'ollama_driver_processes': [{'pid':k[0],'gpu_uuid':k[1],'sampled_peak_used_mib':max(v),
                                        'scope':'external shared Ollama process; model/image attribution not established'} for k,v in ollama_processes.items()],
            'torch_peak_allocated_mib': None, 'torch_peak_reserved_mib': None, 'post_load_memory': None,
            'missing_gpu_samples': sum(s['gpus'] is None for s in samples),
            'missing_process_samples': sum(s['processes'] is None for s in samples),
            'missing_ollama_ps_samples': sum(s.get('ollama_models') is None for s in samples),
            'errors_by_scope': dict(Counter(e['scope'] for s in samples for e in s.get('errors', []))),
            'collection_seconds_sum': sum(s['collection_seconds'] for s in samples),
            'collector_thread_cpu_seconds_sum': sum(s['collector_thread_cpu_seconds'] for s in samples),
            'overhead_note': 'Collector wall/CPU measured separately; child nvidia-smi CPU and perturbation of inference are not fully measured. No matched real-generation overhead experiment.'}


class SummaryAccumulator:
    """Retain peaks/counters, not days of 1 Hz raw samples in RAM.

    The observer still writes every original sample to samples.jsonl.
    """
    def __init__(self):
        self.value = summarize([])
        self.workers = {}
        self.ollama = {}

    @staticmethod
    def merge_peak(target, source, field):
        target[field] = max(target[field], source[field])
        if 'last_observed_used_mib' in source:
            target['last_observed_used_mib'] = source['last_observed_used_mib']

    def add(self, sample):
        current = summarize([sample])
        result = self.value
        for field in ('samples', 'missing_gpu_samples', 'missing_process_samples', 'missing_ollama_ps_samples',
                      'collection_seconds_sum', 'collector_thread_cpu_seconds_sum'):
            result[field] += current[field]
        counts = Counter(result['errors_by_scope']); counts.update(current['errors_by_scope'])
        result['errors_by_scope'] = dict(counts)
        for field, peak in (('gpu_device_wide', 'sampled_peak_used_mib'),
                            ('ollama_models', 'sampled_peak_reported_model_vram_bytes')):
            for key, row in current[field].items():
                if key not in result[field]:
                    result[field][key] = row
                else:
                    self.merge_peak(result[field][key], row, peak)
        for field, store, keys in (('worker_processes', self.workers, ('role', 'method', 'pid', 'gpu_uuid')),
                                   ('ollama_driver_processes', self.ollama, ('pid', 'gpu_uuid'))):
            for row in current[field]:
                key = tuple(row[k] for k in keys)
                if key not in store:
                    store[key] = row
                    result[field].append(row)
                else:
                    self.merge_peak(store[key], row, 'sampled_peak_used_mib')

    def summary(self):
        return self.value
