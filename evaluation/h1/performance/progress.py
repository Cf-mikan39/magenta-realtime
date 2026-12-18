"""Read saved artifacts for terminal/file progress; no inference hooks."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import time

from evaluation.h1.common import atomic

LABELS = {'V1': 'Gemini', 'V2': 'Gemma', 'V3': 'Qwen', 'D1': 'Direct-Audio CLIP',
          'D2': 'Direct-Audio ImageBind', 'D3': 'Direct-Text CLIP', 'D4': 'Direct-Text ImageBind'}
STAGES = [('vlm_'+m+'.log', 'vlm', m) for m in ('V1', 'V2', 'V3')]
STAGES += [('project_'+m+'.log', 'project', m) for m in ('D1', 'D2', 'D3', 'D4')]
STAGES += [('generate_None.log', 'generate', None), ('aggregate_None.log', 'aggregate', None)]
JST = timezone(timedelta(hours=9), 'JST')


def optional_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def artifact_count(folder, *, exclude_attempts=False):
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.name.endswith('.json') and
               (not exclude_attempts or not p.name.endswith('_attempts.json')) and p.is_file())


def snapshot(root, observer, images):
    root, observer = Path(root), Path(observer)
    conditions = {m: artifact_count(root/('conditions' if m.startswith('V') else 'embeddings')/m,
                                   exclude_attempts=True) for m in LABELS}
    audio = artifact_count(root/'audio')  # JSON is written AFTER its WAV is saved.
    queue = optional_json(observer/'gemini_queue/summary.json')
    queue_event = optional_json(observer/'gemini_queue/progress.json')
    local_event = optional_json(observer/'local_vlm/progress.json')
    if local_event:
        for method in ('V2', 'V3'):
            conditions[method] = max(conditions[method], artifact_count(observer/'local_vlm/conditions'/method))
        if queue.get('status') == 'complete':
            conditions['V1'] = max(conditions['V1'], queue.get('completed', 0))
    stage, method = 'preparing', None
    for file, candidate, candidate_method in STAGES:
        if (root/'logs'/file).exists():
            stage, method = candidate, candidate_method
    if optional_json(root/'summary.json').get('status') == 'complete':
        stage, method = 'complete', None
    elif optional_json(root/'logs/failure.json'):
        stage = 'failed'
    elif stage == 'preparing':
        if local_event:
            stage, method = 'local_vlm', local_event.get('method')
        elif queue or queue_event:
            stage = 'gemini_queue'
    return {'stage': stage, 'method': method, 'images_per_method': images,
            'conditions': conditions, 'condition_files': sum(conditions.values()),
            'expected_condition_files': images*len(LABELS),
            'audio_files': audio, 'expected_audio_files': images*len(LABELS),
            'audio_percent': 100*audio/(images*len(LABELS)) if images else None,
            'gemini_queue': {k:queue[k] for k in ('status', 'completed', 'processed', 'invalid_count') if k in queue},
            'queue_event': {k:queue_event[k] for k in ('event', 'completed', 'total', 'seconds', 'next_request_utc') if k in queue_event},
            'scope': 'Counts of atomically saved condition/audio manifests; diagnostic only, not streaming-step progress or artifact integrity verification'}


class Reporter:
    def __init__(self, root, output, images, interval=5., *, clock=time.monotonic, emit=print):
        self.root, self.output, self.images = Path(root), Path(output), images
        self.interval, self.clock, self.emit = interval, clock, emit
        self.started = clock()
        self.last_poll = self.last_print = float('-inf')
        self.last_key = None
        self.collection_seconds = 0.
        self.failures = 0

    def poll(self, *, force=False, exit_code=None):
        now = self.clock()
        if not force and now-self.last_poll < self.interval:
            return
        self.last_poll = now
        started = time.perf_counter()
        try:
            value = snapshot(self.root, self.output, self.images)
            value['elapsed_seconds'] = now-self.started
            value['timestamp_jst'] = datetime.now(JST).isoformat(timespec='seconds')
            if exit_code is not None:
                value['exit_code'] = exit_code
                value['execution_status'] = 'complete' if exit_code == 0 else 'child_stopped'
            elapsed = int(value['elapsed_seconds'])
            label = '登録・モデル検証／準備中'
            if value['stage'] in ('vlm', 'project', 'local_vlm'):
                method = value['method']; count = value['conditions'][method]
                label = f"{LABELS[method]} {count}/{self.images} ({100*count/self.images:.1f}%)"
            elif value['stage'] == 'generate':
                label = 'MRT2ロード／音楽生成'
            elif value['stage'] == 'aggregate':
                label = '生成結果の集計・試聴ページ作成'
            elif value['stage'] == 'complete':
                label = '音楽生成・集計完了'
            elif value['stage'] == 'failed':
                label = 'ワーカー停止（段階別ログを確認）'
            elif value['stage'] == 'gemini_queue':
                queue, event = value['gemini_queue'], value['queue_event']
                count = queue.get('completed', event.get('completed'))
                label = f'Geminiキャッシュ確認 {count}/{self.images}' if count is not None else 'Gemini収集／キャッシュ確認'
                if event.get('event') == 'waiting':
                    label += '（次回要求まで待機）'
            if exit_code is not None:
                label += f' | 実行終了 code={exit_code}'
            text = (f"[{value['timestamp_jst']}] {label} | 条件 {value['condition_files']}/{value['expected_condition_files']}"
                    f" | 保存済み音楽 {value['audio_files']}/{value['expected_audio_files']} ({value['audio_percent']:.1f}%)"
                    f" | 経過 {elapsed//3600:02d}:{elapsed//60%60:02d}:{elapsed%60:02d}")
            key = (value['stage'], value['method'], tuple(value['conditions'].values()), value['audio_files'],
                   value['gemini_queue'].get('completed'), value['queue_event'].get('event'), exit_code)
            atomic(self.output/'progress.json', value)
            if force or key != self.last_key or now-self.last_print >= 30:
                with (self.output/'progress.log').open('a', encoding='utf-8') as f:
                    f.write(text+'\n')
                with (self.output/'progress.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(value, ensure_ascii=False)+'\n')
                self.emit(text, flush=True)
                self.last_print, self.last_key = now, key
        except Exception as exc:
            # A missing/unreadable progress file must not terminate generation
            # or the existing memory observer. Do not print provider data.
            self.failures += 1
            if force or now-self.last_print >= 30:
                self.emit('[H1] 進捗表示を取得できません: '+type(exc).__name__, flush=True)
                self.last_print = now
        finally:
            self.collection_seconds += time.perf_counter()-started
