"""Explicit, auditable input amendment; preserve provider responses verbatim."""
import copy
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import tempfile

from evaluation.h1.common import absolute, atomic, digest, identity, read
from evaluation.h1.conditions import request_identity


def first5(text):
    """Only fix overlength tag lists; all other frozen validation stays intact."""
    from magenta_rt.vlm import parse_music_tags
    parse_music_tags(text, allow_extra_tags=True)
    fields = [field.strip() for field in text.split(',') if field.strip()]
    effective = ', '.join(fields[:5]) if len(fields) > 5 else text
    parse_music_tags(effective, allow_extra_tags=False)
    return effective


def cache_fingerprint(value):
    if value.get('status') != 'complete' or value.get('fingerprint') != identity({k:v for k,v in value.items() if k != 'fingerprint'}):
        raise ValueError('Cache status/fingerprint mismatch')


def replace_bytes(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile('wb', dir=path.parent, delete=False) as f:
        f.write(data)
        temporary = f.name
    os.replace(temporary, path)


def verify_manifest(registration, path, *, applied=True):
    path = Path(path)
    manifest = read(path)
    if manifest['schema'] != 'h1_first5_tag_amendment_v1' or manifest['base_registration'] != registration['signature']:
        raise ValueError('Input amendment registration mismatch')
    for spec in (manifest['policy_source'], manifest['implementation']):
        if digest(spec['path']) != spec['sha256']:
            raise ValueError('Input amendment policy/implementation changed')
    cache_root = absolute(registration['config']['cache'])/'vlm_text'
    for item in manifest['changes']:
        if Path(item['active_cache']).resolve() != cache_root/(item['key']+'.json'):
            raise ValueError('Amendment cache path mismatch')
        for prefix in ('original', 'effective'):
            if digest(item[prefix+'_archive']) != item[prefix+'_sha256']:
                raise ValueError('Amendment archive changed')
        original, effective = read(item['original_archive']), read(item['effective_archive'])
        cache_fingerprint(original); cache_fingerprint(effective)
        if original['key'] != item['key'] or effective['key'] != item['key']:
            raise ValueError('Amendment request identity changed')
        if effective['raw'] != first5(original['raw']):
            raise ValueError('Effective tags differ from the deterministic rule')
        if original['response'] != effective['response'] or original['attempts'] != effective['attempts']:
            raise ValueError('Provider response/attempt history must remain unchanged')
        if applied and digest(item['active_cache']) != item['effective_sha256']:
            raise ValueError('Applied input amendment cache changed')
    return manifest


def verify_amendments(registration):
    output = registration.get('config', {}).get('output')
    if not output:
        return []
    result = []
    for reference in sorted((absolute(output)/'input_amendments').glob('*.json')):
        ref = read(reference)
        if ref.get('schema') != 'h1_input_amendment_ref_v1' or digest(ref['manifest']) != ref['sha256']:
            raise ValueError('Input amendment reference changed')
        value = verify_manifest(registration, ref['manifest'])
        result.append({'reference': str(reference), 'reference_sha256': digest(reference),
                       'manifest': ref['manifest'], 'manifest_sha256': ref['sha256'],
                       'policy_id': value['policy']['id'], 'changed_inputs': len(value['changes']),
                       'disclosure': value['policy']['disclosure']})
    return result


def apply(registration, errors_path, policy_path, output):
    """User-authorized two-entry amendment, with restartable prepared archives."""
    root = absolute(registration['config']['output'])
    if (root/'main').exists():
        raise ValueError('Apply this input amendment before Test music generation starts')
    output = Path(output).resolve()
    policy_path = Path(policy_path).resolve()
    policy = read(policy_path)
    if policy.get('schema') != 'h1_first5_tag_policy_v1' or policy.get('max_fields') != 5:
        raise ValueError('Invalid first-five rule')
    cache = absolute(registration['config']['cache'])/'vlm_text'
    reference = root/'input_amendments/first5_tags_20261208.json'
    with (cache/'.gemini_queue.lock').open('a') as global_lock:
        try:
            fcntl.flock(global_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Gemini collector is active; leave its inputs unchanged') from None
        manifest_path = output/'manifest.json'
        if not manifest_path.exists():
            errors = read(errors_path)
            if errors['registration'] != registration['signature'] or errors['count'] != 2 or len(errors['errors']) != 2:
                raise ValueError('Expected the two recorded overlength Gemini responses')
            rows = {r['id']:r for r in registration['dataset']['sets']['main']}
            model = registration['models']['methods']['V1']; settings = registration['config']['vlm']
            prepared = []
            for error in errors['errors']:
                row = rows[error['image_id']]
                key = request_identity(model, row['image_sha256'], identity(settings['prompt']), settings, registration['preprocess'])
                source = cache/(key+'.json')
                if key != error['key'] or str(source) != error['cache_path'] or digest(source) != error['cache_sha256']:
                    raise ValueError('Recorded original cache identity changed')
                original = read(source); cache_fingerprint(original)
                effective_raw = first5(original['raw'])
                if effective_raw == original['raw']:
                    raise ValueError('Expected an overlength response')
                prepared.append((error, key, source, original, effective_raw))
            if len({item[1] for item in prepared}) != 2:
                raise ValueError('Duplicate input amendment entry')
            output.mkdir(parents=True, exist_ok=False)
            (output/'original').mkdir(); (output/'effective').mkdir()
            changes = []
            for error, key, source, original, effective_raw in prepared:
                original_file = output/'original'/(key+'.json')
                original_file.write_bytes(source.read_bytes())
                (output/'original'/(key+'.txt')).write_text(original['raw'], encoding='utf-8')
                effective = copy.deepcopy(original)
                effective['raw'] = effective_raw
                effective['postprocessing'] = {'policy_id': policy['id'], 'manifest': str(manifest_path),
                    'original_archive': str(original_file), 'original_sha256': digest(original_file),
                    'original_raw_sha256': hashlib.sha256(original['raw'].encode()).hexdigest(),
                    'meaning': 'raw is the adopted input; response.raw remains the actual unmodified API response'}
                effective.pop('fingerprint')
                effective['fingerprint'] = identity(effective)
                effective_file = output/'effective'/(key+'.json'); atomic(effective_file, effective)
                (output/'effective'/(key+'.txt')).write_text(effective_raw, encoding='utf-8')
                changes.append({'image_id': error['image_id'], 'key': key, 'active_cache': str(source),
                    'original_archive': str(original_file), 'original_sha256': digest(original_file),
                    'effective_archive': str(effective_file), 'effective_sha256': digest(effective_file),
                    'original_field_count': len([f for f in original['raw'].split(',') if f.strip()]),
                    'adopted_field_count': 5, 'adopted_field_indices_zero_based': list(range(5))})
            atomic(manifest_path, {'schema': 'h1_first5_tag_amendment_v1', 'base_registration': registration['signature'],
                'created_utc': datetime.now(timezone.utc).isoformat(), 'policy': policy,
                'policy_source': {'path': str(policy_path), 'sha256': digest(policy_path)},
                'implementation': {'path': str(Path(__file__).resolve()), 'sha256': digest(__file__)},
                'stage_at_adoption': 'Gemini Test collection complete; Main music generation and Test acoustic metrics not started',
                'changes': changes})
        value = verify_manifest(registration, manifest_path, applied=False)
        ref = {'schema': 'h1_input_amendment_ref_v1', 'manifest': str(manifest_path), 'sha256': digest(manifest_path)}
        if reference.exists() and read(reference) != ref:
            raise ValueError('Different amendment is already published')
        if (root/'main').exists():
            raise ValueError('Test music generation started during amendment preparation')
        # Take the same per-entry locks as the frozen cache reader. If an earlier
        # attempt was interrupted after one replacement, the prepared archive
        # permits completing it without touching or recreating the originals.
        with ExitStack() as stack:
            for item in value['changes']:
                lock = stack.enter_context((cache/(item['key']+'.lock')).open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX)
            for item in value['changes']:
                sha = digest(item['active_cache'])
                if sha not in (item['original_sha256'], item['effective_sha256']):
                    raise ValueError('Active input differs from original and prepared derivative')
            for item in value['changes']:
                if digest(item['active_cache']) != item['effective_sha256']:
                    replace_bytes(item['active_cache'], Path(item['effective_archive']).read_bytes())
        verify_manifest(registration, manifest_path)
        atomic(reference, ref)
        atomic(output/'application.json', {'status': 'applied_and_verified', 'changed_inputs': 2,
               'manifest_sha256': digest(manifest_path), 'reference': str(reference), 'api_calls': 0,
               'original_registration_modified': False, 'test_music_generated': False})
    return verify_amendments(registration)
