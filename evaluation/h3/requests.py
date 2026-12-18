"""H3-only pacing, durable physical request cap and raw-response recovery."""
import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import json
from pathlib import Path
import time
from evaluation.h3.common import atomic, checked, digest, identity, publish, read


def retry_after(value, now):
    if not value: return 0.
    try: return max(0., float(value))
    except ValueError:
        try: return max(0., parsedate_to_datetime(value).timestamp()-now)
        except (ValueError, TypeError, OverflowError): return 0.


async def gemini_once(model, jpeg, settings, path):
    import httpx
    from evaluation.h1.performance.gemini_queue import infer_once
    class Capture(httpx.AsyncHTTPTransport):
        header = None
        async def handle_async_request(self, request):
            response = await super().handle_async_request(request)
            self.header = response.headers.get('Retry-After')
            return response
    transport = Capture(retries=0)
    try:
        return await infer_once(model, jpeg, settings, path, transport=transport)
    finally:
        if Path(path).exists():
            journal = read(path)
            journal['retry_after_seconds'] = retry_after(transport.header, time.time())
            atomic(path, journal)


class Queue:
    """One sequential Gemini queue, cumulative cap survives process restart."""
    def __init__(self, root, config, cap, *, wall=time.time, sleep=time.sleep, infer=gemini_once):
        self.root, self.config, self.cap = Path(root), config, cap
        if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
            raise ValueError('Explicit positive physical Gemini request cap required')
        for k in ('min_interval_seconds', 'max_backoff_seconds', 'retry_budget_seconds_per_item'):
            if not isinstance(config[k], (int, float)) or not 0 < config[k] < float('inf'):
                raise ValueError('Expected positive finite Gemini queue settings')
        self.wall, self.sleep, self.infer = wall, sleep, infer
        self.root.mkdir(parents=True, exist_ok=True)

    def event(self, event, **fields):
        row = {'event': event, 'unix': self.wall(), **fields}
        with (self.root / 'events.jsonl').open('a') as f: f.write(json.dumps(row, allow_nan=False)+'\n')
        print('[H3 Gemini] ' + json.dumps(row), flush=True)

    def request(self, model, jpeg, settings, key):
        # Cross-run lock serializes requests and protects cumulative accounting.
        with (self.root / '.queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            item = self.root / 'responses' / (key+'.json')
            if item.exists(): return checked(item)['response']
            folder = self.root / 'attempts' / key
            folder.mkdir(parents=True, exist_ok=True)
            attempts = sorted(folder.glob('*.json'))
            # Recover a successful SDK response after a crash before publication;
            # never pay for the same completed response again.
            for path in attempts:
                journal = read(path)
                if journal.get('attempts', [{}])[-1].get('status') == 'complete' and isinstance(journal.get('response', {}).get('raw'), str):
                    response = {'raw': journal['response']['raw'], 'response': journal['response'],
                                'attempts': journal['attempts'], 'provider': 'gemini', 'model': model['model']}
                    publish(item, {'key': key, 'response': response, 'recovered_success': True})
                    return response
            state_file = self.root / 'state.json'
            state = read(state_file) if state_file.exists() else {}
            if state.get('in_flight_key') == key:
                reserved = Path(state['in_flight_journal'])
                if not reserved.exists():
                    raise RuntimeError('Prior Gemini request has unknown completion; inspect state before manually authorizing another billed call')
            started = self.wall()
            while True:
                state_file = self.root / 'state.json'
                state = read(state_file) if state_file.exists() else {'physical_requests': 0, 'not_before': 0.}
                if state['physical_requests'] >= self.cap:
                    self.event('request_cap_reached', used=state['physical_requests'], cap=self.cap)
                    raise RuntimeError('Cumulative Gemini request cap reached; resume only with an explicitly increased cap')
                wait = max(0., state['not_before']-self.wall())
                if self.wall()-started+wait > self.config['retry_budget_seconds_per_item']:
                    raise RuntimeError('Retry wait budget exhausted; existing responses preserved for resume')
                if wait:
                    self.event('waiting', seconds=wait)
                    self.sleep(min(wait, 60))
                    continue
                attempts = sorted(folder.glob('*.json'))
                path = folder / (str(len(attempts)+1).zfill(6)+'.json')
                # Reserve a call BEFORE transmission, including interrupted calls.
                state['physical_requests'] += 1
                state['not_before'] = self.wall()+settings['timeout_seconds']+self.config['min_interval_seconds']
                state['in_flight_key'] = key
                state['in_flight_journal'] = str(path)
                atomic(state_file, state)
                self.event('request_started', key=key, physical_requests=state['physical_requests'], cap=self.cap)
                failed = False
                try:
                    result = asyncio.run(self.infer(model, jpeg, settings, path))
                except Exception:
                    failed = True
                    journal = read(path) if path.exists() else {}
                    record = journal.get('attempts', [{}])[-1]
                    if not record.get('retryable_transport'):
                        self.event('nonretryable_failure', exception_type=record.get('exception_type'))
                        raise RuntimeError('Gemini request failed; see sanitized attempt journal') from None
                    self.event('retryable_failure', http_status=record.get('http_status'))
                else:
                    publish(item, {'key': key, 'response': result, 'recovered_success': False})
                    self.event('request_complete', key=key)
                    return result
                finally:
                    # Base interval is measured from END of call, conservatively.
                    journal = read(path) if path.exists() else {}
                    attempts = sorted(folder.glob('*.json'))
                    failures = sum(read(p).get('attempts', [{}])[-1].get('status') != 'complete' for p in attempts)
                    delay = self.config['min_interval_seconds']
                    if failed:
                        delay = max(min(self.config['max_backoff_seconds'], delay*2**min(max(0, failures-1), 20)),
                                    journal.get('retry_after_seconds', 0.))
                    state['not_before'] = self.wall()+delay
                    if path.exists():
                        state.pop('in_flight_key',None); state.pop('in_flight_journal',None)
                    atomic(state_file, state)


def tags(response):
    from evaluation.h1.performance.tag_policy import first5
    from magenta_rt.vlm import parse_music_tags
    raw = response['raw']
    effective = first5(raw)
    adopted = list(parse_music_tags(effective))
    fields = [t.strip() for t in raw.split(',') if t.strip()]
    return {'raw': raw, 'effective_raw': effective, 'tags': adopted, 'texts': adopted,
            'aggregation': 'per_tag_mapper_mean', 'first5_applied': raw != effective,
            'raw_field_count': len(fields), 'unique_tag_count': len(adopted),
            'repeated_tag_fields': len(fields)-len(set(t.lower() for t in fields)),
            'postprocessing': 'H1 first5 before dedup; no quality/content retry'}
