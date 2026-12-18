"""Only existing manifests/journals; never infer timings from file mtimes."""
from pathlib import Path
from evaluation.h1.common import read, digest, identity, verify_files
from .timing import FIELDS, seconds, rtf


def extract(root, allow_main=False, allow_partial=False):
    root = Path(root).resolve()
    plan = read(root / 'plan.json')
    if plan['mode'] == 'main' and not allow_main:
        raise ValueError('Test extraction requires explicit --allow-main after user execution')
    if plan['mode'] not in ('pilot', 'main', 'smoke'):
        raise ValueError('Unknown generation mode')
    seal = root / 'summary.json'
    if seal.exists():
        complete = read(seal)
        if complete['status'] != 'complete' or complete['registration'] != plan['signature']:
            raise ValueError('Wrong/incomplete generation completion')
        verify_files(root, complete['files'])
    elif not allow_partial:
        raise ValueError('Completed generation required; partial extraction must be explicit')
    records = []
    configuration = plan['config']
    initialization = read(root / 'logs/generation_environment.json') if (root / 'logs/generation_environment.json').exists() else {}
    clips = {(x['image_id'], x['method']): (p, x) for p in sorted((root / 'audio').glob('*.json')) for x in [read(p)]}
    expected_pairs = {(r['id'], m) for r in plan['selected'] for m in plan['methods']}
    if (not set(clips).issubset(expected_pairs) or len(clips) != len(list((root / 'audio').glob('*.json'))) or
        seal.exists() and set(clips) != expected_pairs):
        raise ValueError('Missing/duplicate/unexpected audio manifests')
    for row in plan['selected']:
        if row['split'] != ('test' if plan['mode'] == 'main' else 'val'):
            raise ValueError('Performance split mismatch')
        for method in plan['methods']:
            timings = dict.fromkeys(FIELDS)
            status = {k: 'not_measured' for k in FIELDS}
            if method.startswith('V'):
                for key in ('image_encoder', 'projection_mlp'):
                    status[key] = 'not_applicable'
            else:
                for key in ('vlm_response', 'musiccoca', 'tag_average'):
                    status[key] = 'not_applicable'
                if method in ('D1', 'D2'):
                    status['mapper'] = 'not_applicable'
            folder = root / ('conditions' if method.startswith('V') else 'embeddings') / method
            condition_path = folder / (row['id'] + '.json')
            item = read(condition_path) if condition_path.exists() else None
            clip_pair = clips.get((row['id'], method))
            record = {'schema': 'h1_performance_v1', 'dataset': 'MUSE-VA', 'split': row['split'],
                      'image_id': row['id'], 'annotation_group_id': row['group_id'], 'method': method,
                      'seed': 0, 'tag_count': len(item['tags']) if item and method.startswith('V') else None,
                      'model': plan['models']['methods'][method], 'mrt2_checkpoint_sha': plan['models']['mrt2_sha256'],
                      'generation_registration': plan['signature'], 'generation_config_sha': identity(configuration),
                      'implementation_version': identity(plan.get('sources', {})),
                      'implementation_sources_ref': 'records.json#/registered_sources',
                      'environment_ref': 'records.json#/registered_environment',
                      'timing_seconds': timings, 'timing_status': status, 'cache_status': 'unknown',
                      'cold_warm': 'unknown', 'gpu_memory': {'measurement_status': 'not_measured',
                          'driver_process_peak_used_mib': None, 'torch_peak_allocated_mib': None,
                          'torch_peak_reserved_mib': None, 'gemini_server_vram': None},
                      'observed_current_condition_seconds': None, 'historical_producer_seconds': None,
                      'historical_vlm_response_seconds': None, 'ollama_reported_seconds': None,
                      'current_attempt_journal': None, 'source_manifest': str(clip_pair[0]) if clip_pair else None,
                      'source_manifest_sha': digest(clip_pair[0]) if clip_pair else None,
                      'status': 'complete' if clip_pair else 'missing_audio', 'warnings': [],
                      'mrt2': {'audio_seconds': None, 'streaming_steps': None, 'rtf': None,
                               'initialization_seconds_shared': seconds(initialization.get('initialization_seconds')),
                               'initialization_scope': 'one shared MRT2 constructor including checkpoint load/AOT; excludes MusicCoCa constructor'},
                      'scope': 'H1 sequential auxiliary; no formal H4 latency/concurrency claim'}
            record['cache_scope'] = 'image/tag producer only; condition cache status unknown; audio generated separately'
            if item:
                if item.get('status') != 'complete' or item.get('id') != row['id'] or item.get('image_sha256') != row['image_sha256']:
                    raise ValueError('Condition manifest mismatch')
                record['condition_manifest'] = str(condition_path)
                record['condition_manifest_sha'] = digest(condition_path)
                if method.startswith('V'):
                    record['observed_current_condition_seconds'] = seconds(item['seconds_including_cache'])
                    record['historical_vlm_response_seconds'] = seconds(sum(a['seconds'] for a in item.get('attempts', []))) if item.get('attempts') else None
                    journal = folder / (row['id'] + '_attempts.json')
                    if journal.exists():
                        j = read(journal)
                        if j['attempts'] != item['attempts'] or j['response'] != item['response']:
                            raise ValueError('Current VLM attempt journal differs from condition')
                        record['cache_status'] = 'miss_current_attempt_journal'
                        record['current_attempt_journal'] = str(journal)
                        # Sum measured attempts only, not retry sleeps/client init/parse.
                        timings['vlm_response'] = seconds(sum(a['seconds'] for a in j['attempts']))
                        status['vlm_response'] = 'measured_client_attempts_sum_excludes_backoff'
                        usage = j['response'].get('usage') or {}
                        if method != 'V1':
                            record['ollama_reported_seconds'] = {
                                name: seconds(usage[name] / 1e9) if usage.get(name) is not None else None
                                for name in ('total_duration', 'load_duration', 'prompt_eval_duration', 'eval_duration')}
                    else:
                        record['cache_status'] = 'cache_reused_no_current_journal'
                        record['warnings'].append('No current request journal: historical response timings excluded from current inference aggregates')
                    record['warnings'].append('VLM wall time includes transport/backend overhead; Gemini is not pure model compute')
                else:
                    record['historical_producer_seconds'] = seconds(item.get('seconds'))
                    record['warnings'].append('Saved producer time combines preprocessing+encoder+MLP; cache hit/miss in this run was not recorded')
            if clip_pair:
                path, clip = clip_pair
                if clip['status'] != 'complete' or clip['registration'] != plan['signature'] or clip['method'] != method:
                    raise ValueError('Generation clip mismatch')
                if digest(root / clip['wav']) != clip['wav_sha256']:
                    raise ValueError('WAV checksum mismatch')
                timings['mrt2_generation'] = seconds(clip['seconds'])
                status['mrt2_generation'] = 'measured_generate_independent_wall_including_rvq_state_assembly_host_transfer'
                record['mrt2'].update(audio_seconds=clip['audio']['seconds'], streaming_steps=clip['actual_conditioning']['streaming_steps'],
                                      rtf=rtf(timings['mrt2_generation'], clip['audio']['seconds']))
                record['warnings'].append('MRT2 time excludes constructor/WAV export; includes existing observer wrappers and host synchronization')
            record['warnings'].append('Do not sum historical, cached, nested or shared timings into per-image end-to-end latency')
            records.append(record)
    expected = len(plan['selected']) * len(plan['methods'])
    return {'schema': 'h1_performance_v1', 'status': 'complete' if seal.exists() else 'partial',
            'mode': plan['mode'], 'registered_sources': plan.get('sources', {}), 'registered_environment': plan.get('environments'), 'run_root': str(root),
            'expected_records': expected, 'records': records, 'shared_initialization': initialization,
            'meaning': 'Only directly recorded current timings aggregate as current inference; historical producer data remain separate'}
