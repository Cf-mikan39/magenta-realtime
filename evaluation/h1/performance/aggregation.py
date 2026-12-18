"""Keep current calls, historical producers, shared initialization and memory apart."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import numpy as np
from evaluation.h1.common import atomic
from .timing import FIELDS, seconds


def statistics(values):
    finite = [seconds(v) for v in values if v is not None]
    if not finite:
        return {'n': 0, 'missing': len(values), 'mean': None, 'median': None, 'std': None, 'p95': None, 'max': None}
    a = np.asarray(finite)
    return {'n': len(a), 'missing': len(values) - len(a), 'mean': float(a.mean()), 'median': float(np.median(a)),
            'std': float(a.std()), 'p95': float(np.percentile(a, 95)), 'max': float(a.max())}


def aggregate(value, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = value['records']
    atomic(output / 'records.json', value)
    with (output / 'records.jsonl').open('x', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    methods = sorted({r['method'] for r in rows})
    summaries = {}
    def current_stat(subset, key):
        applicable = [r for r in subset if r['timing_status'][key] != 'not_applicable']
        return statistics([r['timing_seconds'][key] for r in applicable]) | {'not_applicable': len(subset)-len(applicable)}
    for method in methods:
        subset = [r for r in rows if r['method'] == method]
        summaries[method] = {'rows': len(subset), 'cache_status': dict(Counter(r['cache_status'] for r in subset)),
                             'status': dict(Counter(r['status'] for r in subset)),
                             'current_seconds': {key: current_stat(subset, key) for key in FIELDS},
                             'rtf': statistics([r['mrt2']['rtf'] for r in subset]),
                             'observed_condition_wall_seconds': statistics([r['observed_current_condition_seconds'] for r in subset]),
                             'historical_producer_seconds': statistics([r['historical_producer_seconds'] for r in subset]),
                             'historical_vlm_response_seconds': statistics([r['historical_vlm_response_seconds'] for r in subset]),
                             'ollama_reported_seconds': {key: statistics([(r['ollama_reported_seconds'] or {}).get(key) for r in subset])
                                                         for key in ('total_duration','load_duration','prompt_eval_duration','eval_duration')}}
    summary = {'status': value['status'], 'mode': value['mode'], 'methods': summaries,
               'shared_initialization': value['shared_initialization'],
               'external_memory': value.get('external_memory'),
               'gemini_queue': value.get('gemini_queue'),
               'local_vlm': value.get('local_vlm'),
               'rtf_scope': 'MRT2 generate_independent wall / actual audio duration; includes its RVQ/state/assembly/device_get; excludes model constructor and WAV export',
               'missing_policy': 'null means not measured/not applicable; no inference imputed from cache read or artifact mtimes',
               'h4': 'Not concurrent realtime/first-audio/network playback latency evidence'}
    atomic(output / 'summary.json', summary)
    columns = ['method', 'metric', 'scope', 'unit', 'n', 'missing', 'not_applicable', 'mean', 'median', 'std', 'p95', 'max']
    with (output / 'timings.csv').open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns); w.writeheader()
        for method, values in summaries.items():
            for key, stat in values['current_seconds'].items():
                w.writerow({'method': method, 'metric': key, 'scope': 'current', 'unit': 'ms',
                            **{k: v * 1000 if v is not None and k not in ('n','missing','not_applicable') else v for k,v in stat.items()}})
            for key in ('historical_producer_seconds', 'observed_condition_wall_seconds', 'historical_vlm_response_seconds', 'rtf'):
                stat = values[key]
                scale = 1 if key == 'rtf' else 1000
                w.writerow({'method': method, 'metric': key, 'scope': 'historical_only' if key.startswith('historical') else 'current_coarse',
                            'unit': 'ratio' if key == 'rtf' else 'ms',
                            **{k: v * scale if v is not None and k not in ('n','missing') else v for k,v in stat.items()}})
    def cell(v, scale=1):
        return '未計測' if v is None else f'{v*scale:.3f}'
    lines = ['# H1補助性能集計', '', 'H1順次処理の参考値。H4の同時実行性能や音切れの保証ではない。', '',
             '|方式|VLM応答中央値 ms|応答p95 ms|有効／未計測|Encoder単独|MLP単独|Mapper／RVQ単独|条件構築合計|',
             '|---|---:|---:|---|---|---|---|---|']
    for method in methods:
        s = summaries[method]['current_seconds']['vlm_response']
        is_na = s['not_applicable'] == summaries[method]['rows']
        lines.append(f"|{method}|{'対象外' if is_na else cell(s['median'],1000)}|{'対象外' if is_na else cell(s['p95'],1000)}|{s['n']}／{s['missing']}|未計測|未計測|未計測|未計測|")
    lines += ['', 'Directの既存secondsは前処理＋Encoder＋MLPを含む過去キャッシュproducer時間。現在の推論時間として平均しない。', '',
              '|方式|MRT2生成中央値 s|p95 s|RTF中央値|RTF p95|有効件数|方式別MRT2 Peak VRAM|',
              '|---|---:|---:|---:|---:|---:|---|']
    for method in methods:
        s, r = summaries[method]['current_seconds']['mrt2_generation'], summaries[method]['rtf']
        lines.append(f"|{method}|{cell(s['median'])}|{cell(s['p95'])}|{cell(r['median'])}|{cell(r['p95'])}|{s['n']}|未計測|")
    lines += ['', '全方式が同じgenerateワーカープロセスを共有するため、外部VRAMのプロセスPeakを各方式固有Peakとして割り当てない。',
              'ロード・AOT初期化はshared_initializationで1回の値として保持する。WAV20秒を処理時間として使わない。',
              'Cold/Warmのラベルは未知のまま。初回画像の計測を安定Warm性能と決めつけない。']
    if value.get('gemini_queue'):
        q = value['gemini_queue']['summary']
        lines += ['', f"Gemini待機ランナー：API応答合計 {q['api_response_seconds']:.3f} 秒、待機合計 {q['wait_seconds']:.3f} 秒、リクエスト {q['requests']} 回。",
                  '個別の実応答時間・待機・キャッシュHitはgemini_queue/events.jsonlへ記録。MainのV1はキャッシュを使用するため、上表へ推論時間として二重計上しない。']
    if value.get('local_vlm'):
        lines += ['', 'Gemma/Qwenの実要求時間はlocal_vlm/summary.jsonとそのattemptsへ別記。Mainのキャッシュ再利用時間を推論時間として二重計上しない。']
    memory = value.get('external_memory')
    if memory:
        lines += ['', '|外部監視対象|方式／PID|GPU|サンプルPeak MiB|範囲|', '|---|---|---|---:|---|']
        for row in memory['worker_processes']:
            lines.append(f"|{row['role']}|{row['method'] or '全方式共通'} / {row['pid']}|{row['gpu_uuid']}|{row['sampled_peak_used_mib']:.1f}|ワーカープロセス全体・画像共通|")
        lines += ['', 'Device全体、Ollama報告のmodel residency bytes、ワーカーdriver MiBはsummary.jsonで別々に保存。Allocated/Reserved、ロード直後、画像別Peakは未計測。']
        with (output / 'memory_stages.csv').open('x', newline='', encoding='utf-8') as f:
            fields=['role','method','pid','gpu_uuid','sampled_peak_used_mib','first_observed_used_mib','last_observed_used_mib','scope']
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(memory['worker_processes'])
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    # One simple distribution figure; unavailable fields are never plotted as zero.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    for j, method in enumerate(methods):
        subset = [r for r in rows if r['method'] == method]
        for ax, values in zip(axes, ([r['timing_seconds']['vlm_response'] for r in subset], [r['mrt2']['rtf'] for r in subset])):
            values = [v for v in values if v is not None]
            if values:
                ax.scatter(values, [j]*len(values), s=18, alpha=.6)
    for ax, title in zip(axes, ('Current VLM response wall seconds (missing excluded)', 'MRT2 RTF (sequential offline generation)')):
        ax.set_yticks(range(len(methods)), methods); ax.set_title(title, fontsize=9); ax.grid(axis='x', alpha=.2)
    axes[1].axvline(1, color='gray', linewidth=.7)
    fig.savefig(output / 'performance.svg'); plt.close(fig)
    return summary
