#!/usr/bin/env python3
"""Read-only analysis of sealed H1 common624 results; no model inference."""
import collections
import itertools
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/h1_main_review_matplotlib')
import numpy as np
from evaluation.h1.common import read, digest, atomic, METHODS
from evaluation.h1.metrics.pipeline import verify_complete

RUN = ROOT / 'outputs/evaluation/h1_audio_metrics_624_01/main'
OUT = ROOT / 'outputs/evaluation/h1_main_review_20261209_01'
METRICS = RUN / 'aggregate/analysis_001/metrics.json'
GEN = ROOT / 'outputs/evaluation/h1_multimodal_01/main'
PRIMARY = ['target_va_distance', 'reference_va_distance', 'clap_audio_reference_cosine',
           'clap_audio_text_music_tags', 'clap_audio_text_music_caption']
LABELS = ['Gemini', 'Gemma', 'Qwen', 'Audio CLIP', 'Audio ImageBind', 'Text CLIP', 'Text ImageBind']


def main():
    if (OUT / 'complete.json').exists():
        raise ValueError('Review already sealed; use a separately named output for a new analysis')
    print('Verifying sealed evaluation artifacts...', flush=True)
    completion = read(RUN / 'complete.json')
    assert completion['status'] == 'complete'
    verify_complete(RUN, completion)
    print('Reading saved metrics; no audio/model inference...', flush=True)
    d = read(METRICS)
    assert d['counts']['references'] == 624 and d['counts']['generated'] == 4368 and d['counts']['failed'] == 0
    refs = [r for r in d['per_sample'] if r['method'] == 'Reference']
    ids = {r['image_id'] for r in refs}
    assert len(refs) == len(ids) == 624
    summary = {'scope': 'Saved Test results and manifests only; no tuning or new inference',
               'metrics': str(METRICS), 'metrics_sha256': digest(METRICS), 'script_sha256': digest(__file__),
               'completion_verified': True, 'counts': d['counts'],
               'groups': len({r['annotation_group_id'] for r in refs}),
               'unique_reference_audio_sha': len({r['audio_sha'] for r in refs}),
               'amendment': read(RUN / 'amendment.json'),
               'primary': {}, 'audio': {}, 'vlm': {}, 'conditions': {},
               'va': d['va_correlations'], 'strata_quadrant': d['strata']['target_va_quadrant'],
               'paired': {k: d['statistics'][k] for k in PRIMARY + ['clap_paired_minus_shuffled']},
               'fad': d['fad'], 'reference_tags': {}, 'retrieval': {}}
    manifests = {}
    generated_complete = read(GEN / 'summary.json')
    assert generated_complete['status'] == 'complete' and generated_complete['clip_count'] == 4375
    for method in ['Reference'] + list(METHODS):
        rows = [r for r in d['per_sample'] if r['method'] == method]
        assert len(rows) == 624 and {r['image_id'] for r in rows} == ids
        numeric = ['target_va_distance', 'reference_va_distance', 'valence', 'arousal']
        if method != 'Reference':
            numeric += PRIMARY + ['passt_kl_reference_to_generated']
        assert all(math.isfinite(r[k]) for r in rows for k in numeric)
        originals = [r['audio_diagnostics']['vggish']['original_interval'] for r in rows]
        evaluation = [z['evaluation_input'] for r in rows for z in r['audio_diagnostics'].values()]
        summary['audio'][method] = {
            'nonfinite_samples_original': sum(z['nonfinite_samples'] for z in originals),
            'silent_original_clips': sum(z['silent'] for z in originals),
            'original_over1_clips': sum(z['abs_gt1_samples'] > 0 for z in originals),
            'original_max_peak': max(z['peak'] for z in originals),
            'original_median_rms': float(np.median([z['rms'] for z in originals])),
            'original_over1_fraction_median': float(np.median([z['abs_gt1_fraction'] for z in originals])),
            'evaluation_max_peak': max(z['peak'] for z in evaluation),
            'nonfinite_samples_evaluation': sum(z['nonfinite_samples'] for z in evaluation),
            'silent_evaluation_backend_records': sum(z['silent'] for z in evaluation)}
        if method == 'Reference':
            continue
        summary['primary'][method] = {k: d['statistics'][k]['methods'][method] for k in PRIMARY}
        summary['primary'][method].update({
            'fad_' + name: result['methods'][method]['value'] for name, result in d['fad'].items()})
        assert all(math.isfinite(summary['primary'][method]['fad_' + name]) for name in d['fad'])
        rt = d['clap_retrieval'][method]
        summary['retrieval'][method] = {k: v for k, v in rt.items() if not isinstance(v, list)}
        summary['retrieval'][method].update({k: float(np.mean(rt[k])) for k in ['paired_cosine', 'shuffled_cosine', 'negative_mean_cosine']})
        manifests[method] = []
        for row in rows:
            path = Path(row['generation_manifest'])
            assert digest(path) == generated_complete['files'][str(path.relative_to(GEN))]
            clip = read(path)
            assert clip['image_id'] == row['image_id'] and clip['method'] == method
            assert clip['wav_sha256'] == row['audio_sha']
            assert clip['generation_seed'] == 0 and clip['parameter_seed'] == 42
            from evaluation.h1.metrics.common_input import conditioning
            conditioning(clip, 500)
            manifests[method].append(clip)
        token_counts = collections.Counter(tuple(r['rvq12'][:6]) for r in manifests[method])
        wav_counts = collections.Counter(r['wav_sha256'] for r in manifests[method])
        summary['conditions'][method] = {'unique_rvq6': len(token_counts), 'largest_rvq6_cluster': max(token_counts.values()),
                                         'unique_wav_sha': len(wav_counts), 'largest_wav_cluster': max(wav_counts.values())}
    for method in ['V1', 'V2', 'V3']:
        conditions = []
        for image_id in sorted(ids):
            path = GEN / 'conditions' / method / (image_id + '.json')
            assert digest(path) == generated_complete['files'][str(path.relative_to(GEN))]
            row = read(path)
            assert row['status'] == 'complete' and 1 <= len(row['tags']) <= 5
            conditions.append(row)
        counts = collections.Counter(t.casefold() for row in conditions for t in row['tags'])
        summary['vlm'][method] = {'images': len(conditions),
            'tag_counts': dict(collections.Counter(len(r['tags']) for r in conditions)),
            'unique_tag_strings': len(counts), 'top_tags': counts.most_common(12),
            'cinematic_images': sum(any('cinematic' in t.casefold() for t in r['tags']) for r in conditions),
            'unique_ordered_tag_lists': len({tuple(t.casefold() for t in r['tags']) for r in conditions}),
            'representatives': [{'id': r['id'], 'raw': r['raw']} for r in conditions[:3]]}
    summary['same_image_pairs'] = {}
    by = {m: {r['image_id']: r for r in rows} for m, rows in manifests.items()}
    for a, b in itertools.combinations(METHODS, 2):
        summary['same_image_pairs'][a + '-' + b] = {
            'equal_rvq6': sum(by[a][i]['rvq12'][:6] == by[b][i]['rvq12'][:6] for i in ids),
            'equal_wav_sha': sum(by[a][i]['wav_sha256'] == by[b][i]['wav_sha256'] for i in ids)}
    for kind, v in d['tag_evaluation']['Reference'].items():
        summary['reference_tags'][kind] = {k: v[k] for k in ['eligible_images', 'eligible_groups', 'class_count', 'annotation_coverage', 'micro']}
    summary['supplementary'] = {
        m: {'genre_strict_top5': d['statistics']['genre_strict_any_hit@5']['methods'][m]['mean'],
            'genre_family_top5': d['statistics']['genre_family_any_hit@5']['methods'][m]['mean'],
            'instrument_strict_micro_recall5': d['tag_evaluation'][m]['instrument_strict']['micro']['recall@5'],
            'instrument_family_micro_recall5': d['tag_evaluation'][m]['instrument_family']['micro']['recall@5'],
            'passt_kl': d['statistics']['passt_kl_reference_to_generated']['methods'][m]['mean']} for m in METHODS}
    if OUT.exists() and (not (OUT / 'summary.json').exists() or read(OUT / 'summary.json')['metrics_sha256'] != summary['metrics_sha256']):
        raise ValueError('Existing partial review belongs to different inputs')
    OUT.mkdir(parents=True, exist_ok=True)
    atomic(OUT / 'summary.json', summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#3366aa'] * 3 + ['#b34a36'] * 2 + ['#418252'] * 2
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    for ax, key, title in zip(axes.flat, ['fad_vggish', 'target_va_distance', 'clap_audio_reference_cosine', 'reference_va_distance'],
                               ['FAD-VGGish (lower)', 'Target VA distance (lower)', 'CLAP audio-reference (higher)', 'Reference VA distance (lower)']):
        values = [summary['primary'][m][key] if key.startswith('fad_') else summary['primary'][m][key]['mean'] for m in METHODS]
        ax.barh(LABELS, values, color=colors)
        if not key.startswith('fad_'):
            cis = np.array([summary['primary'][m][key]['ci95_group_bootstrap'] for m in METHODS])
            ax.errorbar(values, LABELS, xerr=np.array([np.array(values)-cis[:, 0], cis[:, 1]-np.array(values)]), fmt='none', ecolor='black', capsize=3)
        ax.invert_yaxis(); ax.set_title(title); ax.set_xlim(left=0); ax.grid(axis='x', alpha=.2)
    fig.suptitle('MUSE-VA Test common624 / one fixed generation seed\nBars: mean; error bars: annotation-group bootstrap 95% CI (unadjusted); FAD: point estimate')
    fig.savefig(OUT / 'primary.png', dpi=160); fig.savefig(OUT / 'primary.svg'); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout='constrained')
    for ax, axis in zip(axes, ['valence', 'arousal']):
        data = [[r['target_' + axis] for r in refs], [r[axis] for r in refs]]
        data += [[r[axis] for r in d['per_sample'] if r['method'] == m] for m in METHODS]
        ax.boxplot(data, labels=['Target', 'Reference'] + LABELS, showfliers=False)
        ax.tick_params(axis='x', labelrotation=55); ax.set_ylim(1, 9); ax.set_title(axis + ' / boxes=IQR, whiskers=1.5 IQR; outliers hidden')
    fig.suptitle('DEAM prediction compression: same fixed preprocessing for Reference and Generated')
    fig.savefig(OUT / 'va_distributions.png', dpi=160); fig.savefig(OUT / 'va_distributions.svg'); plt.close(fig)
    atomic(OUT / 'complete.json', {'status': 'complete', 'files': {p.name: digest(p) for p in OUT.iterdir() if p.is_file()}})
    print('Saved verified offline analysis: ' + str(OUT), flush=True)


if __name__ == '__main__':
    main()
