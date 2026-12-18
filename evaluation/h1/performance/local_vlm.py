"""Prefill local VLM caches with the same frozen inference and first-five rule."""
import asyncio
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
from pathlib import Path
import time

from evaluation.h1.common import ROOT, absolute, atomic, digest, identity, read
from evaluation.h1.conditions import cache_value, infer_vlm, ollama_server_digests, request_identity
from .tag_policy import cache_fingerprint, first5, replace_bytes, verify_amendments, verify_manifest

DEFAULT = ROOT/'evaluation/h1/performance/configs/local_vlm_first5.json'


def validate(config):
    if config.get('schema') != 'h1_local_vlm_first5_v1' or not isinstance(config.get('enabled'), bool):
        raise ValueError('Invalid local VLM policy')
    if config.get('methods') != ['V2', 'V3'] or type(config.get('max_fields')) is not int or config['max_fields'] != 5:
        raise ValueError('Use the declared Gemma/Qwen first-five policy')
    if not absolute(config['archive_root']).is_relative_to(ROOT/'outputs/evaluation'):
        raise ValueError('Use outputs/evaluation for original response archives')
    return config


def seal_policy(reg, config_path):
    main_audio = absolute(reg['config']['output'])/'main/audio'
    if any(main_audio.glob('*.json')) or any(main_audio.glob('*.wav')):
        raise ValueError('Adopt this policy before Test music generation starts')
    path = absolute(config_path); config = validate(read(path))
    archive = absolute(config['archive_root']); archive.mkdir(parents=True, exist_ok=True)
    payload = {'schema': 'h1_local_vlm_policy_registration_v1', 'base_registration': reg['signature'],
        'policy': config, 'policy_source': {'path': str(path), 'sha256': digest(path)},
        'implementation': {'path': str(Path(__file__).resolve()), 'sha256': digest(__file__)},
        'shared_first5_implementation': {'path': str(Path(first5.__code__.co_filename).resolve()),
                                       'sha256': digest(first5.__code__.co_filename)},
        'stage': 'Original Gemini amendment retained; local VLM input policy extended before remaining inference and all Test music generation'}
    target = archive/'policy_registration.json'
    if target.exists():
        if read(target) != payload:
            raise ValueError('Local VLM policy/implementation changed after its adoption')
    else:
        atomic(target, payload)
    return config, {'path': str(target), 'sha256': digest(target)}


def verify_policy(reg):
    """Validate already-adopted policy without creating an execution output."""
    config = validate(read(DEFAULT)); path = absolute(config['archive_root'])/'policy_registration.json'
    if not path.exists():
        return None
    record = read(path)
    if record['base_registration'] != reg['signature'] or record['policy'] != config:
        raise ValueError('Local VLM adopted policy mismatch')
    for key in ('policy_source', 'implementation', 'shared_first5_implementation'):
        spec = record[key]
        if digest(spec['path']) != spec['sha256']:
            raise ValueError('Adopted local VLM source/policy changed')
    return {'path': str(path), 'sha256': digest(path), 'methods': config['methods'], 'max_fields': 5}


def adopt(reg, method, row, config, config_path):
    """Archive an overlength complete response before replacing its adopted raw.

    Caller owns the queue lock; each cache uses the frozen reader's own lock.
    A prepared manifest makes replacement/publication restartable.
    """
    if method not in config['methods']:
        raise ValueError('Method outside local VLM policy')
    c = reg['config']; model = reg['models']['methods'][method]
    key = request_identity(model, row['image_sha256'], identity(c['vlm']['prompt']), c['vlm'], reg['preprocess'])
    cache = absolute(c['cache'])/'vlm_text'; source = cache/(key+'.json')
    folder = absolute(config['archive_root'])/method/key
    manifest_path = folder/'manifest.json'
    reference = absolute(c['output'])/'input_amendments'/('local_first5_'+method+'_'+key+'.json')
    with (cache/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = read(source); cache_fingerprint(original)
        if original['key'] != key:
            raise ValueError('Local VLM request identity mismatch')
        if not manifest_path.exists():
            effective_raw = first5(original['raw'])
            if effective_raw == original['raw']:
                return original, False
            if folder.exists():
                # Resume staging after an interrupted write, preserving any
                # original archive that already exists.
                archived = folder/'original.json'
                if archived.exists() and digest(archived) != digest(source):
                    raise ValueError('Prepared local VLM original differs from cache')
            folder.mkdir(parents=True, exist_ok=True)
            original_file = folder/'original.json'
            if not original_file.exists():
                original_file.write_bytes(source.read_bytes())
            (folder/'original.txt').write_text(original['raw'], encoding='utf-8')
            effective = copy.deepcopy(original); effective['raw'] = effective_raw
            effective['postprocessing'] = {'policy_id': config['id'], 'manifest': str(manifest_path),
                'original_archive': str(original_file), 'original_sha256': digest(original_file),
                'meaning': 'raw is the first-five adopted input; response.raw/usage/attempts remain the actual provider response'}
            effective.pop('fingerprint'); effective['fingerprint'] = identity(effective)
            effective_file = folder/'effective.json'; atomic(effective_file, effective)
            (folder/'effective.txt').write_text(effective_raw, encoding='utf-8')
            atomic(manifest_path, {'schema': 'h1_first5_tag_amendment_v1', 'base_registration': reg['signature'],
                'created_utc': datetime.now(timezone.utc).isoformat(), 'policy': config,
                'policy_source': {'path': str(absolute(config_path)), 'sha256': digest(absolute(config_path))},
                'implementation': {'path': str(Path(__file__).resolve()), 'sha256': digest(__file__)},
                'stage_at_adoption': 'Local VLM cache preparation before Test music generation',
                'method': method, 'changes': [{'image_id': row['id'], 'key': key, 'active_cache': str(source),
                    'original_archive': str(original_file), 'original_sha256': digest(original_file),
                    'effective_archive': str(effective_file), 'effective_sha256': digest(effective_file),
                    'original_field_count': len([f for f in original['raw'].split(',') if f.strip()]),
                    'adopted_field_count': 5, 'adopted_field_indices_zero_based': list(range(5))}]})
        value = verify_manifest(reg, manifest_path, applied=False)
        item = value['changes'][0]
        ref = {'schema': 'h1_input_amendment_ref_v1', 'manifest': str(manifest_path), 'sha256': digest(manifest_path)}
        if reference.exists() and read(reference) != ref:
            raise ValueError('Local VLM amendment reference changed')
        if digest(source) not in (item['original_sha256'], item['effective_sha256']):
            raise ValueError('Local VLM cache differs from original/prepared derivative')
        if digest(source) != item['effective_sha256']:
            replace_bytes(source, Path(item['effective_archive']).read_bytes())
        verify_manifest(reg, manifest_path)
        atomic(reference, ref)
        return read(source), True


def prepare_cached(reg, config_path=DEFAULT):
    """Offline preparation only: adopt existing overlength Gemma/Qwen caches."""
    config, policy = seal_policy(reg, config_path)
    if not config['enabled']:
        raise ValueError('Local VLM policy disabled')
    cache = absolute(reg['config']['cache'])/'vlm_text'; cache.mkdir(parents=True, exist_ok=True)
    counts = {}
    with (cache/'.gemini_queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for method in config['methods']:
            done = changed = 0; model = reg['models']['methods'][method]; settings = reg['config']['vlm']
            for row in reg['dataset']['sets']['main']:
                key = request_identity(model, row['image_sha256'], identity(settings['prompt']), settings, reg['preprocess'])
                if not (cache/(key+'.json')).exists():
                    continue
                _, transformed = adopt(reg, method, row, config, config_path)
                done += 1; changed += transformed
            counts[method] = {'cached_inputs': done, 'first5_records': changed}
    return {'policy': policy, 'methods': counts, 'new_inference': False}


def prefetch(reg, output, config_path=DEFAULT, *, infer=infer_vlm, client=None):
    """Same request keys/payloads and Ollama identity checks as frozen vlm_texts."""
    import httpx
    from magenta_rt.vlm import prepare_image, parse_music_tags
    config, policy = seal_policy(reg, config_path)
    if not config['enabled']:
        raise ValueError('Local VLM policy disabled')
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    c = reg['config']; settings = c['vlm']; rows = reg['dataset']['sets']['main']
    cache = absolute(c['cache'])/'vlm_text'; cache.mkdir(parents=True, exist_ok=True)
    own_client = client is None
    client = client or httpx.Client(timeout=settings['timeout_seconds'])
    stats = {}; completed_run = False
    atomic(output/'policy.json', {'registration': reg['signature'], 'policy': policy,
           'input_amendments_before': verify_amendments(reg), 'timing_scope': 'Fresh request attempts only; cache reuse excluded'})
    lock = (cache/'.gemini_queue.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for method in config['methods']:
            model = reg['models']['methods'][method]; server_identity = None
            if model['provider'] != 'ollama':
                raise ValueError('Local VLM collector requires the registered Ollama provider')
            result_stats = {'completed': 0, 'cache_reused': 0, 'fresh_requests': 0,
                            'api_response_seconds': 0., 'first5_records': 0}
            stats[method] = result_stats
            atomic(output/'progress.json', {'stage': 'local_vlm', 'method': method, 'completed': 0,
                                          'total': len(rows), 'status': 'checking_model'})
            try:
                expected = ollama_server_digests(model, reg['models']['ollama_root'])
                tags = client.get(settings['ollama_host']+'/api/tags'); tags.raise_for_status()
                found = [m for m in tags.json().get('models', []) if m.get('name') == model['model']]
                if len(found) != 1 or found[0].get('digest', '').removeprefix('sha256:') not in expected:
                    raise ValueError('Registered local VLM model identity mismatch: '+method)
                version = client.get(settings['ollama_host']+'/api/version'); version.raise_for_status()
                server_identity = {'model': found[0], 'server_version': version.json(),
                    'registered_manifest_sha256': model['manifest_sha256'], 'verified_manifest_digests': expected}
                for row in rows:
                    key = request_identity(model, row['image_sha256'], identity(settings['prompt']), settings, reg['preprocess'])
                    journal = output/method/'attempts'/(row['id']+'_attempts.json')
                    called = False; started = time.perf_counter()
                    def produce():
                        nonlocal called
                        called = True
                        if digest(row['image_path']) != row['image_sha256']:
                            raise ValueError('Registered local VLM image changed')
                        jpeg = prepare_image(Path(row['image_path']).read_bytes())
                        return asyncio.run(infer(model, jpeg, settings, journal))
                    cache_value(cache, key, produce)
                    item, transformed = adopt(reg, method, row, config, config_path)
                    tags = parse_music_tags(item['raw'], allow_extra_tags=False)
                    elapsed = time.perf_counter()-started
                    atomic(output/'conditions'/method/(row['id']+'.json'), {**item, 'id': row['id'],
                        'image_sha256': row['image_sha256'], 'tags': list(tags), 'cache_reused': not called,
                        'seconds_including_cache': elapsed, 'server_identity': server_identity})
                    result_stats['completed'] += 1; result_stats['cache_reused'] += not called
                    result_stats['fresh_requests'] += called; result_stats['first5_records'] += transformed
                    if called:
                        result_stats['api_response_seconds'] += sum(a['seconds'] for a in item['attempts'])
                    atomic(output/'progress.json', {'stage': 'local_vlm', 'method': method,
                        'completed': result_stats['completed'], 'total': len(rows), 'cache_reused': not called,
                        'first5_records': result_stats['first5_records'], 'status': 'collecting'})
            finally:
                if server_identity is not None:
                    unloaded = client.post(settings['ollama_host']+'/api/generate', json={'model': model['model'], 'keep_alive': 0})
                    unloaded.raise_for_status()
        verify_amendments(reg)
        completed_run = True
        atomic(output/'progress.json', {'stage': 'local_vlm', 'method': 'V3', 'completed': len(rows),
                                      'total': len(rows), 'status': 'complete'})
    finally:
        atomic(output/'summary.json', {'status': 'complete' if completed_run else 'incomplete',
            'registration': reg['signature'], 'policy': policy, 'methods': stats,
            'timing_scope': 'Fresh local VLM client attempt seconds; excludes cache reads, first5 postprocessing and model identity checks'})
        lock.close()
        if own_client:
            client.close()
