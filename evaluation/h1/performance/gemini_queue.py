"""Pace registered Gemini requests before the unchanged Main consumes its cache.

No global monkey patches, generated-content retries, or registration edits.
Sleep is outside the response timer/timeout. The inherited VlmBackend.infer
builds the unchanged request payload; only the HTTP transport disables retries.
"""
import asyncio
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

from evaluation.h1.common import absolute, atomic, digest, identity, read
from evaluation.h1.conditions import cache_value, request_identity


async def infer_once(model, jpeg, settings, attempt_path, *, transport=None):
    """Same frozen backend payload, exactly one SDK/HTTP attempt, no sleep."""
    import httpx
    from google import genai
    from google.genai import types
    from magenta_rt.vlm import VlmBackend, MODELS, INSTRUCTION
    if MODELS[model['key']] != ('gemini', model['model']) or INSTRUCTION != settings['prompt']:
        raise ValueError('Registered Gemini model/prompt differs from live backend')
    if not os.environ.get('GEMINI_API_KEY'):
        raise ValueError('GEMINI_API_KEY missing')

    class SingleRequestBackend(VlmBackend):
        def __init__(self):
            self.provider, self.model = MODELS[model['key']]
            self.timeout = settings['timeout_seconds']
            # A custom httpx transport also avoids aiohttp's implicit connection
            # retry. No retry settings enter GenerateContentConfig or the body.
            self.client = genai.Client(api_key=os.environ['GEMINI_API_KEY'], http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
                async_client_args={'transport': transport if transport is not None else httpx.AsyncHTTPTransport(retries=0)})).aio

    backend = SingleRequestBackend()
    original = backend.client
    captured = {}
    async def content(**kwargs):
        response = await original.models.generate_content(**kwargs)
        usage = getattr(response, 'usage_metadata', None)
        captured.update(raw=response.text or '', model_version=getattr(response, 'model_version', None),
                        usage=usage.model_dump(mode='json') if usage is not None else None)
        return response
    backend.client = SimpleNamespace(models=SimpleNamespace(generate_content=content), aclose=original.aclose)
    start = time.perf_counter()
    try:
        raw = await asyncio.wait_for(backend.infer(jpeg), timeout=settings['timeout_seconds'])
        rates = settings['gemini_pricing']; usage = captured.get('usage') or {}
        ip, op = rates['input_usd_per_million_tokens'], rates['output_usd_per_million_tokens']
        captured['estimated_success_response_usd'] = ((usage.get('prompt_token_count', 0)*ip + usage.get('candidates_token_count', 0)*op)/1e6
                                                    if ip is not None and op is not None else None)
        attempts = [{'attempt': 1, 'status': 'complete', 'seconds': time.perf_counter()-start}]
        atomic(attempt_path, {'attempts': attempts, 'response': captured})
        return {'raw': raw, 'response': captured, 'attempts': attempts, 'provider': 'gemini', 'model': model['model']}
    except Exception as exc:
        code = getattr(getattr(exc, 'response', None), 'status_code', getattr(exc, 'code', None))
        transient = isinstance(exc, (httpx.TransportError, asyncio.TimeoutError)) or code in (429, 500, 502, 503, 504)
        atomic(attempt_path, {'attempts': [{'attempt': 1, 'status': 'failed', 'exception_type': type(exc).__name__,
               'http_status': code if isinstance(code, int) else None, 'retryable_transport': transient,
               'seconds': time.perf_counter()-start}], 'response': captured})
        raise RuntimeError('Gemini request failed; inspect sanitized queue journal') from None
    finally:
        await backend.close()


def validate(config):
    if config.get('schema') != 'h1_gemini_queue_v1' or not isinstance(config.get('enabled'), bool):
        raise ValueError('Invalid Gemini queue configuration')
    for key in ('request_interval_seconds', 'max_backoff_seconds', 'max_retry_wait_seconds_per_image'):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Positive finite Gemini queue setting required: ' + key)
    if config['max_backoff_seconds'] < config['request_interval_seconds']:
        raise ValueError('Gemini max backoff must be at least the request interval')
    if not isinstance(config.get('continue_after_invalid_output', False), bool):
        raise ValueError('continue_after_invalid_output must be a boolean')
    return config


class RequestQueue:
    def __init__(self, config, output, state, *, sleep=time.sleep, wall=time.time,
                 clock=time.monotonic, infer=infer_once):
        self.config = validate(config)
        self.output, self.state = Path(output), Path(state)
        self.sleep, self.wall, self.clock, self.infer = sleep, wall, clock, infer
        self.wait_seconds = 0.
        self.response_seconds = 0.
        self.request_count = 0

    def event(self, kind, **fields):
        value = {'event': kind, 'utc': datetime.fromtimestamp(self.wall(), timezone.utc).isoformat(), **fields}
        with (self.output/'events.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(value, allow_nan=False) + '\n')
        atomic(self.output/'progress.json', value)
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def request(self, model, jpeg, settings, key):
        attempts = []
        consecutive_failures = 0
        start = self.clock()
        delay = self.config['request_interval_seconds']
        while True:
            last = read(self.state)['last_request_finished_unix'] if self.state.exists() else None
            if last is not None and (isinstance(last, bool) or not isinstance(last, (int, float)) or not math.isfinite(last)):
                raise ValueError('Invalid persisted Gemini pacing timestamp')
            wait = max(0., last + delay - self.wall()) if last is not None else 0.
            # The quota budget also covers API time. Never silently loop forever
            # on a permanently unavailable/free-tier-ineligible model.
            if self.clock() - start + wait > self.config['max_retry_wait_seconds_per_image']:
                self.event('retry_budget_exhausted', key=key, attempts=len(attempts))
                raise RuntimeError('Gemini retry budget exhausted; successful caches preserved')
            if wait:
                self.event('waiting', key=key, seconds=wait,
                           next_request_utc=datetime.fromtimestamp(self.wall()+wait, timezone.utc).isoformat())
                before = self.clock()
                try:
                    self.sleep(wait)
                finally:
                    self.wait_seconds += self.clock() - before
                # Recheck the persisted deadline if sleep returned early.
                continue
            number = len(attempts) + 1
            path = self.output/'attempts'/key/(str(number).zfill(5)+'.json')
            self.event('request_started', key=key, attempt=number)
            self.request_count += 1
            try:
                result = asyncio.run(self.infer(model, jpeg, settings, path))
            except Exception:
                journal = read(path) if path.exists() else {}
                entries = journal.get('attempts', [])
                if len(entries) != 1 or entries[0].get('status') != 'failed':
                    raise RuntimeError('Gemini adapter failed before a recorded request; inspect sanitized logs') from None
                record = {**entries[0], 'attempt': number}
                attempts.append(record)
                self.response_seconds += record['seconds']
                atomic(self.output/'items'/(key+'.json'), {'status': 'retrying_or_failed', 'attempts': attempts})
                status = record.get('http_status')
                self.event('request_failed', key=key, attempt=number, http_status=status,
                           exception_type=record.get('exception_type'))
                if status == 429 or record.get('retryable_transport'):
                    # Unattended collection must survive temporary service
                    # failures too (503/timeouts), not just quota responses.
                    # The shared per-image time budget remains the hard limit.
                    consecutive_failures += 1
                    delay = min(self.config['max_backoff_seconds'],
                                self.config['request_interval_seconds'] * 2**min(consecutive_failures-1, 20))
                else:
                    raise RuntimeError('Gemini non-retryable failure; inspect sanitized queue attempt logs') from None
            else:
                entries = result['attempts']
                attempts.extend({**entry, 'attempt': number+i} for i, entry in enumerate(entries))
                self.response_seconds += sum(entry['seconds'] for entry in entries)
                result = {**result, 'attempts': attempts, 'execution_queue': {
                    'config': self.config, 'implementation_sha256': digest(__file__),
                    'meaning': 'Original request payload; operational pacing/retries outside API response timer'}}
                atomic(self.output/'items'/(key+'.json'), {'status': 'complete', 'attempts': attempts})
                self.event('request_complete', key=key, attempt=number)
                return result
            finally:
                # Preserve pacing after success, failure, or an interrupted call.
                atomic(self.state, {'last_request_finished_unix': self.wall()})


def prefetch(registration, output, config):
    """Explicit execution only; use exactly the registered Main image list."""
    from magenta_rt.vlm import prepare_image, parse_music_tags
    config = validate(config)
    if not config['enabled']:
        raise ValueError('Gemini queue disabled')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    c = registration['config']
    from .tag_policy import verify_amendments
    amendments = verify_amendments(registration)
    settings = c['vlm']
    model = registration['models']['methods']['V1']
    if model['provider'] != 'gemini':
        raise ValueError('V1 must be registered Gemini')
    cache_root = absolute(c['cache'])/'vlm_text'
    cache_root.mkdir(parents=True, exist_ok=True)
    queue = RequestQueue(config, output, cache_root/'.gemini_queue_state.json')
    provenance = {'registration': registration['signature'], 'config': config,
                  'input_amendments': amendments,
                  'config_sha256': identity(config), 'implementation_sha256': digest(__file__),
                  'timing_scope': 'API response seconds exclude pacing/backoff; total wall includes both',
                  'cache_key': 'unchanged original model/image/prompt/settings/preprocess',
                  'cache_hits_are_current_inference': False}
    atomic(output/'config.json', provenance)
    started = time.perf_counter()
    completed = cached = processed = 0
    invalid = []
    total = len(registration['dataset']['sets']['main'])
    with (cache_root/'.gemini_queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another Gemini queue is active; no new requests started') from None
        try:
            for row in registration['dataset']['sets']['main']:
                key = request_identity(model, row['image_sha256'], identity(settings['prompt']), settings, registration['preprocess'])
                called = False
                before_api, before_wait = queue.response_seconds, queue.wait_seconds
                def produce():
                    nonlocal called
                    called = True
                    if digest(row['image_path']) != row['image_sha256']:
                        raise ValueError('Registered image changed')
                    jpeg = prepare_image(Path(row['image_path']).read_bytes())
                    return queue.request(model, jpeg, settings, key)
                result = cache_value(cache_root, key, produce)
                # Same validation as frozen vlm_texts, never regenerate an
                # undesirable/malformed response based on Test content.
                processed += 1
                cached += not called
                try:
                    parse_music_tags(result['raw'], allow_extra_tags=settings['allow_extra_tags'])
                except ValueError as exc:
                    if not config.get('continue_after_invalid_output', False):
                        raise
                    invalid.append({'image_id': row['id'], 'key': key, 'image_sha256': row['image_sha256'],
                                    'cache_path': str(cache_root/(key+'.json')),
                                    'cache_sha256': digest(cache_root/(key+'.json')),
                                    'error_type': 'ValueError', 'message': str(exc)})
                    atomic(output/'validation_errors.json', {'registration': registration['signature'],
                           'count': len(invalid), 'errors': invalid,
                           'policy': 'Retain original responses; no trimming, regeneration, relaxed validation, or Main generation'})
                    queue.event('image_invalid', image_id=row['id'], key=key, completed=completed,
                                processed=processed, total=total, invalid_count=len(invalid), cache_reused=not called,
                                current_api_response_seconds=queue.response_seconds-before_api if called else None,
                                current_wait_seconds=queue.wait_seconds-before_wait)
                    continue
                completed += 1
                queue.event('image_complete', completed=completed, total=len(registration['dataset']['sets']['main']),
                            processed=processed, invalid_count=len(invalid), image_id=row['id'], key=key, cache_reused=not called,
                            current_api_response_seconds=queue.response_seconds-before_api if called else None,
                            current_wait_seconds=queue.wait_seconds-before_wait)
        finally:
            status = 'complete' if completed == total else 'blocked_invalid_outputs' if processed == total and invalid else 'incomplete'
            atomic(output/'summary.json', {**provenance, 'status': status,
                   'completed': completed, 'processed': processed, 'total': total, 'invalid_count': len(invalid),
                   'validation_errors_path': str(output/'validation_errors.json') if invalid else None,
                   'cache_reused_count': cached, 'requests': queue.request_count,
                   'api_response_seconds': queue.response_seconds, 'wait_seconds': queue.wait_seconds,
                   'wall_seconds': time.perf_counter()-started})
        if invalid:
            queue.event('collection_blocked_invalid_outputs', completed=completed, processed=processed,
                        total=total, invalid_count=len(invalid))
            raise RuntimeError('Gemini collection finished with invalid outputs; Main not started. Review validation_errors.json; original responses retained')
