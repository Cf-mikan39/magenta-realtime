"""Saved features only: metrics, group bootstrap, CSV, standalone SVG figures."""
from collections import defaultdict
from pathlib import Path
import csv
import html
import itertools
import json
import math
import numpy as np
from evaluation.h1.common import read, atomic, digest, identity, absolute, METHODS
from .numerics import finite, unit, frechet, va_metrics, classification, paired, correlation, retrieval, musicgen_kl

METHOD_NAMES = {'V1': 'V1 Gemini API', 'V2': 'V2 Gemma', 'V3': 'V3 Qwen',
                'D1': 'D1 Audio CLIP', 'D2': 'D2 Audio ImageBind',
                'D3': 'D3 Text CLIP', 'D4': 'D4 Text ImageBind'}


def load_arrays(value):
    path = Path(value['arrays'])
    if value['status'] != 'complete' or digest(path) != value['sha256'] or value['fingerprint'] != identity({k: v for k, v in value.items() if k != 'fingerprint'}):
        raise ValueError('Saved feature cache checksum mismatch')
    with np.load(path, allow_pickle=False) as f:
        return {k: finite(f[k]) for k in f.files}


def mapped(values, mapping):
    classes = mapping['classes']
    labels = {label for value in values for label in mapping['mappings'].get(value, {}).get('labels', [])}
    unknown = [value for value in values if not mapping['mappings'].get(value, {}).get('labels')]
    return [classes.index(label) for label in sorted(labels)], unknown


def sample_metrics(source, features, reference, c):
    anno = source['annotation']
    scores, detail = {}, {}
    for kind, values in [('genre', [anno['genre']]), ('instrument', anno['lead_instruments'] + anno['supporting_instruments'])]:
        key = kind + '_scores'
        if key not in features:
            continue
        mapping = c[kind + '_mapping']
        positives, unknown = mapped(values, mapping)
        result = classification(features[key], positives, c['classification']['threshold'], c['classification']['top_k'])
        detail[kind] = result | {'unmapped_annotations': unknown, 'labels': mapping['classes']}
        for metric in ('positive_score', 'top1_hit', 'topk_hit', 'precision_proxy', 'recall', 'f1_proxy', 'predicted_count'):
            scores[kind + '_' + metric] = result[metric]
        scores[kind + '_unmapped_fraction'] = len(unknown) / len(values) if values else None
        if key in reference:
            scores[kind + '_reference_score_l1'] = float(np.mean(abs(features[key] - reference[key])))
            scores[kind + '_reference_score_cosine'] = float(unit(features[key]) @ unit(reference[key]))
        if kind == 'instrument':
            for role in ('lead', 'supporting'):
                target, unmapped = mapped(anno[role + '_instruments'], mapping)
                coverage = classification(features[key], target, c['classification']['threshold'])
                scores[role + '_instrument_coverage'] = coverage['recall']
                detail[role] = {'mapped_classes': target, 'unmapped': unmapped, 'meaning': 'presence, not performance role recognition'}
    if 'mood_scores' in features:
        labels = read(absolute(c['models']['essentia_tags']['metadata']['mood']))['classes']
        target = [labels.index(s) for s in c['emotion_mapping']['mappings'].get(anno['emotion'], [])]
        mood = classification(features['mood_scores'], target, c['classification']['threshold'])
        detail['mood'] = mood | {'labels': labels, 'annotation_emotion': anno['emotion'], 'meaning': 'limited mood/theme proxy mapping'}
        scores['mood_positive_score'] = mood['positive_score']
        scores['mood_recall'] = mood['recall']
        if 'mood_scores' in reference:
            scores['mood_reference_score_l1'] = float(np.mean(abs(features['mood_scores'] - reference['mood_scores'])))
    if 'va' in features:
        target = [anno['valence'], anno['arousal']]
        for name, baseline in [('target_va', target), ('reference_va', reference.get('va'))]:
            if baseline is not None:
                # Reference model predictions may be outside 1..9. Keep the
                # raw output and compute distance rather than clamp/reject it.
                if name == 'target_va':
                    result = va_metrics(baseline, features['va'])
                else:
                    d = features['va'] - baseline
                    result = {'distance': float(np.linalg.norm(d)), 'normalized_distance': float(np.linalg.norm(d) / 8),
                              'valence_abs_error': float(abs(d[0])), 'arousal_abs_error': float(abs(d[1])),
                              'valence_squared_error': float(d[0] ** 2), 'arousal_squared_error': float(d[1] ** 2)}
                scores.update({name + '_' + k: float(v) for k, v in result.items()})
        scores.update(valence=float(features['va'][0]), arousal=float(features['va'][1]),
                      target_valence=float(target[0]), target_arousal=float(target[1]))
    if 'clap_audio_embedding' in features:
        audio = unit(features['clap_audio_embedding'])
        if 'clap_audio_embedding' in reference:
            scores['clap_audio_reference_cosine'] = float(audio @ unit(reference['clap_audio_embedding']))
        for field in c['clap_text_fields']:
            # Text ALWAYS comes from the common MUSE reference annotation.
            scores['clap_audio_text_' + field] = float(audio @ unit(features['clap_text_' + field]))
    if 'passt_segment_probs' in features and 'passt_segment_probs' in reference:
        p, q = reference['passt_segment_probs'], features['passt_segment_probs']
        if p.shape != q.shape:
            raise ValueError('PaSST segment alignment mismatch')
        scores['passt_kl_reference_to_generated'] = float(np.mean([musicgen_kl(a, b) for a, b in zip(p, q)]))
        scores['passt_kl_generated_to_reference'] = float(np.mean([musicgen_kl(b, a) for a, b in zip(p, q)]))
    return scores, detail


def class_aggregate(rows, kind):
    valid = [r['classification'][kind] for r in rows if kind in r['classification'] and r['classification'][kind]['supported']]
    if not valid:
        return {'status': 'not_evaluated', 'reason': 'No supported annotation'}
    tp, fp, fn = (sum(r[k] for r in valid) for k in ('tp', 'fp', 'fn'))
    labels = valid[0]['labels']
    per_class = {}
    for j, label in enumerate(labels):
        truth = np.asarray([j in r['positive_classes'] for r in valid])
        prediction = np.asarray([j in r['predicted_classes'] for r in valid])
        t, f, n = int((truth & prediction).sum()), int((~truth & prediction).sum()), int((truth & ~prediction).sum())
        per_class[label] = {'support': int(truth.sum()), 'predicted': int(prediction.sum()),
                            'precision_proxy': t / (t + f) if t + f else 0.,
                            'recall': t / (t + n) if t + n else None,
                            'f1_proxy': 2 * t / (2 * t + f + n) if truth.any() else None}
    supported = [r for r in per_class.values() if r['support']]
    return {'status': 'complete', 'images': len(valid), 'micro_precision_proxy': tp / (tp + fp) if tp + fp else 0.,
            'micro_recall': tp / (tp + fn), 'micro_f1_proxy': 2 * tp / (2 * tp + fp + fn),
            'macro_f1_supported_classes_proxy': float(np.mean([r['f1_proxy'] for r in supported])),
            'per_class': per_class, 'limitation': 'MUSE annotations are incomplete; false positives may be unannotated true instruments/genres.'}


def fad_sets(features, generated, reference, field, c):
    refs = {r['image_id']: r for r in reference}
    methods = sorted({r['method'] for r in generated})
    ids = sorted(refs)
    if not all(field in features[refs[i]['sample_id']] for i in ids):
        return {'status': 'not_evaluated', 'reason': 'Features not extracted'}
    rng = np.random.RandomState(c['statistics']['seed'])
    result = {'status': 'complete', 'implementation': 'symmetric PSD Frechet, sample covariance ddof=1, no ridge',
              'feature_pooling': 'all time patches; no L2/clip-mean conversion for FAD', 'reference_images': len(ids),
              'reference_annotation_groups': len({r['annotation_group_id'] for r in reference}),
              'pilot_warning': len(ids) < 100, 'methods': {}, 'sensitivity': {}, 'bootstrap_unit': 'annotation_group'}
    ref = np.concatenate([features[refs[i]['sample_id']][field] for i in ids])
    result['reference_feature_count'] = len(ref)
    groups = {i: refs[i]['annotation_group_id'] for i in ids}
    buckets = {g: [i for i in ids if groups[i] == g] for g in sorted(set(groups.values()))}
    for method in methods:
        by = {r['image_id']: r for r in generated if r['method'] == method}
        if set(by) != set(ids) or len(by) != sum(r['method'] == method for r in generated):
            raise ValueError('FAD requires identical reference IDs and one fixed seed per method')
        if not all(field in features[by[i]['sample_id']] for i in ids):
            result['methods'][method] = {'status': 'not_evaluated'}
            continue
        gen = np.concatenate([features[by[i]['sample_id']][field] for i in ids])
        value = {'status': 'complete', 'value': frechet(ref, gen), 'generated_images': len(by), 'generated_feature_count': len(gen),
                 'generated_annotation_groups': len({r['annotation_group_id'] for r in by.values()})}
        repeats = c['statistics']['fad_bootstrap_repeats']
        if repeats:
            bootstrap = []
            keys = sorted(buckets)
            for _ in range(repeats):
                sample = [i for j in rng.randint(len(keys), size=len(keys)) for i in buckets[keys[j]]]
                a = np.concatenate([features[refs[i]['sample_id']][field] for i in sample])
                b = np.concatenate([features[by[i]['sample_id']][field] for i in sample])
                bootstrap.append(frechet(a, b))
            value['ci95_group_bootstrap'] = np.percentile(bootstrap, [2.5, 97.5]).tolist()
        result['methods'][method] = value
    order = list(rng.permutation(ids))
    for count in c['statistics']['fad_sensitivity_counts']:
        if count >= len(ids) or count < 2:
            continue
        sample = order[:count]
        a = np.concatenate([features[refs[i]['sample_id']][field] for i in sample])
        result['sensitivity'][str(count)] = {}
        for method in methods:
            by = {r['image_id']: r for r in generated if r['method'] == method}
            if result['methods'][method]['status'] == 'complete':
                b = np.concatenate([features[by[i]['sample_id']][field] for i in sample])
                result['sensitivity'][str(count)][method] = frechet(a, b)
    # Split reference GROUPS, so siblings never occur on both sides.
    keys = list(rng.permutation(sorted(buckets)))
    if len(keys) >= 2:
        half = len(keys) // 2
        left = [i for k in keys[:half] for i in buckets[k]]
        right = [i for k in keys[half:] for i in buckets[k]]
        n = min(len(left), len(right))
        a = np.concatenate([features[refs[i]['sample_id']][field] for i in left[:n]])
        b = np.concatenate([features[refs[i]['sample_id']][field] for i in right[:n]])
        result['reference_reference_disjoint_groups'] = {'images_each': n, 'value': frechet(a, b), 'meaning': 'finite-sample context, not a target FAD to optimize on Test'}
    return result


def csv_file(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)


def figure(path, title, data, scatter=False, axes=None):
    """Standalone scientific SVG generated by Matplotlib (Agg backend)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = {METHOD_NAMES.get(name, name): values for name, values in data.items()}
    colors = ['#0072b2', '#d55e00', '#009e73', '#cc79a7', '#e69f00', '#56b4e9', '#333333', '#777777']
    fig, ax = plt.subplots(figsize=(12, 6), layout='constrained')
    if scatter:
        for j, (name, points) in enumerate(data.items()):
            if points:
                x, y = np.asarray(points).T
                ax.scatter(x, y, s=10, alpha=.4, color=colors[j % len(colors)], label=name + ' n=' + str(len(points)))
        ax.set(xlabel='Valence (target scale 1–9)', ylabel='Arousal (target scale 1–9)')
        if axes:
            ax.set(xlabel=axes[0], ylabel=axes[1])
            ax.plot([1, 9], [1, 9], color='gray', linewidth=.5)
        ax.axhline(5, color='gray', linewidth=.5)
        ax.axvline(5, color='gray', linewidth=.5)
        if any(data.values()):
            ax.legend(loc='best', fontsize=8)
    else:
        labels = list(data)
        for j, name in enumerate(labels):
            values = data[name]
            if values:
                # No random jitter: the horizontal positions are actual values.
                ax.scatter(values, [j] * len(values), s=8, alpha=.25, color=colors[j % len(colors)])
                ax.plot([np.mean(values)], [j], marker='|', color='black', markersize=16, markeredgewidth=2)
                ax.annotate(' n=' + str(len(values)), (1, j), xycoords=('axes fraction', 'data'), fontsize=8)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlabel('Metric value (dots: images; black mark: mean; FAD: one collection value)')
        ax.grid(axis='x', alpha=.2)
    if not any(data.values()):
        ax.text(.5, .5, 'Not evaluated: model features unavailable', transform=ax.transAxes, ha='center')
    ax.set_title(title, fontsize=10, wrap=True)
    fig.savefig(path, format='svg', metadata={'Creator': 'H1 Matplotlib report'})
    plt.close(fig)


def aggregate(run, aggregation_config=None, analysis_name=None):
    run = Path(run)
    plan = read(run / 'plan.json')
    c, inputs = plan['contract']['config'], plan['input']
    if aggregation_config is not None:
        # Saved raw predictions retain their original feature contract. No NN,
        # cache rewrite or reinterpretation of extraction settings is allowed.
        for key in ('models', 'preprocessing', 'clap_text_fields', 'emotion_mapping', 'statistics'):
            if aggregation_config[key] != c[key]:
                raise ValueError('Saved-feature extraction/core aggregation contract changed: ' + key)
        c = aggregation_config
    all_rows = inputs['references'] + inputs['generated']
    features = {r['sample_id']: {} for r in all_rows}
    diagnostics = defaultdict(dict)
    expected = {r['sample_id']: r for r in all_rows}
    enabled = [name for name, spec in c['models'].items() if spec['enabled']]
    for name in enabled:
        value = read(run / 'features' / (name + '.json'))
        if value['status'] != 'complete' or value['contract_sha'] != plan['contract']['sha256']:
            raise ValueError('Incomplete/mismatched feature stage')
        records = value['records']
        if len(records) != len(expected) or {r['sample_id'] for r in records} != set(expected):
            raise ValueError('Partial model feature set; do not report complete results')
        for row in records:
            source = expected[row['sample_id']]
            if row['status'] != 'complete' or row['backend'] != name or row['evaluation_config_sha'] != plan['contract']['sha256']:
                raise ValueError('Per-source feature status/model/config mismatch')
            if any(row[k] != source[k] for k in ('audio_sha', 'reference_audio_sha', 'image_id', 'method', 'annotation_group_id', 'path')):
                raise ValueError('Saved feature/source mismatch')
            features[row['sample_id']].update(load_arrays(row['feature_cache']))
            diagnostics[row['sample_id']][name] = row['feature_cache']['diagnostic']
    refs = {r['image_id']: r for r in inputs['references']}
    rows = []
    for source in all_rows:
        f, reference = features[source['sample_id']], features[refs[source['image_id']]['sample_id']]
        scores, detail = sample_metrics(source, f, reference, c)
        from .tags import sample as tag_sample
        tag_scores, tag_details = tag_sample(source, f, reference, c)
        rows.append({k: v for k, v in source.items() if k != 'annotation'} | {'evaluation_config_sha': plan['contract']['sha256'],
                    'status': 'complete', 'genre': source['annotation']['genre'], 'emotion': source['annotation']['emotion'],
                    'target_va_quadrant': ('highV' if source['annotation']['valence'] >= 5 else 'lowV') + '_' + ('highA' if source['annotation']['arousal'] >= 5 else 'lowA'),
                    'classification': detail, 'tag_details': tag_details,
                    'audio_diagnostics': diagnostics[source['sample_id']], **scores, **tag_scores})
    # Strict/group retrieval is calculated against the same entire reference set.
    retrieval_metrics = {}
    ids = sorted(refs)
    generated = inputs['generated']
    for method in inputs['methods']:
        by = {r['image_id']: r for r in generated if r['method'] == method}
        if all('clap_audio_embedding' in features[by[i]['sample_id']] for i in ids):
            result = retrieval([features[by[i]['sample_id']]['clap_audio_embedding'] for i in ids],
                               [features[refs[i]['sample_id']]['clap_audio_embedding'] for i in ids], [refs[i]['annotation_group_id'] for i in ids])
            retrieval_metrics[method] = result
            for i, image_id in enumerate(ids):
                row = next(r for r in rows if r['method'] == method and r['image_id'] == image_id)
                row.update(clap_strict_rank=result['strict_rank'][i], clap_group_rank=result['group_rank'][i],
                           clap_shuffled_cosine=result['shuffled_cosine'][i],
                           clap_paired_minus_shuffled=result['paired_cosine'][i] - result['shuffled_cosine'][i],
                           clap_paired_minus_negative=(result['paired_cosine'][i] - result['negative_mean_cosine'][i]) if result['negative_mean_cosine'][i] is not None else None)
    metric_names = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and k not in ('generation_seed',)})
    repeats, seed = c['statistics']['bootstrap_repeats'], c['statistics']['seed']
    statistics = {key: paired(rows, key, repeats, seed) for key in metric_names}
    correlations = {}
    for method in ['Reference'] + inputs['methods']:
        rs = [r for r in rows if r['method'] == method]
        correlations[method] = {}
        if rs and all('valence' in r for r in rs):
            for axis in ('valence', 'arousal'):
                pred, gold = [r[axis] for r in rs], [r['target_' + axis] for r in rs]
                correlations[method][axis] = {'pearson_target': correlation(pred, gold), 'spearman_target': correlation(pred, gold, True),
                    'rmse_target': float(np.sqrt(np.mean([(a-b)**2 for a,b in zip(pred,gold)]))),
                    'mae_target': float(np.mean(abs(np.asarray(pred) - gold))),
                    'prediction_distribution': distribution(pred), 'target_distribution': distribution(gold)}
                if method != 'Reference':
                    ref_pred = [next(r[axis] for r in rows if r['method']=='Reference' and r['image_id']==v['image_id']) for v in rs]
                    correlations[method][axis].update(pearson_reference=correlation(pred,ref_pred), spearman_reference=correlation(pred,ref_pred,True),
                        rmse_reference=float(np.sqrt(np.mean((np.asarray(pred)-ref_pred)**2))),
                        mae_reference=float(np.mean(abs(np.asarray(pred)-ref_pred))), reference_distribution=distribution(ref_pred))
    classifications = {method: {kind: class_aggregate([r for r in rows if r['method'] == method], kind) for kind in ('genre', 'instrument', 'mood')}
                       for method in ['Reference'] + inputs['methods']}
    strata = {kind: {label: {metric: paired([r for r in rows if r[kind] == label], metric, repeats, seed) for metric in
                ('target_va_distance', 'clap_audio_reference_cosine', 'genre_positive_score', 'instrument_recall')}
                for label in sorted({r[kind] for r in rows})} for kind in ('genre', 'emotion', 'target_va_quadrant')}
    grouped = []
    method_groups = {'VLM': ['V1', 'V2', 'V3'], 'Direct': ['D1', 'D2', 'D3', 'D4'],
                     'Direct-Audio': ['D1', 'D2'], 'Direct-Text': ['D3', 'D4'], 'CLIP': ['D1', 'D3'], 'ImageBind': ['D2', 'D4']}
    for image_id in ids:
        for name, members in method_groups.items():
            subset = [r for r in rows if r['image_id'] == image_id and r['method'] in members]
            if len(subset) == len(members):
                grouped.append({'image_id': image_id, 'method': name, 'annotation_group_id': refs[image_id]['annotation_group_id'],
                                **{k: float(np.mean([r[k] for r in subset])) for k in metric_names if all(r.get(k) is not None for r in subset)}})
    group_statistics = {key: paired(grouped, key, repeats, seed) for key in metric_names}
    fad = {name: fad_sets(features, generated, inputs['references'], field, c) for name, field in
           [('vggish', 'fad_vggish_features'), ('clap_music', 'fad_clap_features')]}
    from .pipeline import sources, packages
    from .tags import aggregate as tag_aggregate
    tags = tag_aggregate(rows, c)
    result = {'status': 'complete', 'mode': plan['mode'], 'contract': plan['contract'],
              'aggregation_config': c, 'aggregation_config_sha': identity(c),
              'raw_feature_contract_unchanged': plan['contract']['sha256'],
              'metric_tiers': c.get('metric_tiers'), 'tag_evaluation': tags,
              'diagnostic_classification': classifications,
              'counts': {'references': len(inputs['references']), 'generated': len(generated), 'valid': len(rows), 'failed': 0,
                         'meaning': 'Complete registered feature sets only; failures abort, never zero-imputed'},
              'aggregation_sources': sources(), 'aggregation_environment': packages(), 'statistics': statistics,
              'classification': classifications, 'va_correlations': correlations, 'clap_retrieval': retrieval_metrics,
              'fad': fad, 'strata': strata, 'method_groups': group_statistics, 'per_sample': rows, 'interpretation': 'No overall composite score; reference similarity, distribution, attribute agreement and image suitability differ.'}
    n = 1
    while (run / 'aggregate' / f'analysis_{n:03d}').exists():
        n += 1
    if analysis_name and (Path(analysis_name).name != analysis_name or analysis_name in ('.', '..')):
        raise ValueError('analysis-name must be a new plain directory name')
    out = run / 'aggregate' / (analysis_name or f'analysis_{n:03d}')
    out.mkdir(parents=True, exist_ok=False)
    atomic(out / 'metrics.json', result)
    csv_file(out / 'per_sample.csv', rows)
    figures = out / 'figures'
    figures.mkdir()
    context = f"MUSE-VA {inputs['references'][0]['split']}, Ref={len(refs)} x first20s, fixed gain={c['preprocessing']['gain']}"
    for filename, metric, model in [('genre', 'genre_strict_positive_score' if tags else 'genre_positive_score', 'Jamendo Genre supplementary'),
                                    ('instrument', 'instrument_strict_recall@5' if tags else 'instrument_recall', 'Jamendo Instrument supplementary Recall@5'),
                                    ('va_distance', 'target_va_distance', 'DEAM'), ('clap', 'clap_audio_reference_cosine', 'LAION CLAP Music'),
                                    ('kl', 'passt_kl_reference_to_generated', 'PaSST AudioCraft KL')]:
        data = {method: [r[metric] for r in rows if r['method'] == method and r.get(metric) is not None] for method in ['Reference'] + inputs['methods']}
        figure(figures / (filename + '.svg'), model + ' / ' + metric + ' / ' + context, data)
    for name in fad:
        figure(figures / ('fad_' + name + '.svg'), 'FAD-' + name + ' / ' + context,
               {m: [v['value']] for m, v in fad[name].get('methods', {}).items() if v.get('status') == 'complete'})
    coordinates = {m: [(r['valence'], r['arousal']) for r in rows if r['method'] == m and 'valence' in r] for m in ['Reference'] + inputs['methods']}
    figure(figures / 'va_scatter.svg', 'DEAM VA / ' + context, coordinates, scatter=True)
    if tags:
        for axis in ('valence', 'arousal'):
            data = {m: [(next(q[axis] for q in rows if q['method'] == 'Reference' and q['image_id'] == r['image_id']), r[axis])
                        for r in rows if r['method'] == m and axis in r] for m in inputs['methods']}
            figure(figures / ('va_reference_generated_' + axis + '.svg'), 'DEAM Reference vs Generated / ' + axis + ' / ' + context,
                   data, scatter=True, axes=('Reference DEAM ' + axis, 'Generated DEAM ' + axis))
    if tags:
        figure(figures / 'genre_family.svg', 'Genre family max-pooled coarse proxy / ' + context,
               {m: [r['genre_family_any_hit@5'] for r in rows if r['method'] == m and r.get('genre_family_any_hit@5') is not None] for m in ['Reference'] + inputs['methods']})
        figure(figures / 'instrument_family.svg', 'Instrument family image Recall@5 / ' + context,
               {m: [r['instrument_family_recall@5'] for r in rows if r['method'] == m and r.get('instrument_family_recall@5') is not None] for m in ['Reference'] + inputs['methods']})
    lines = ['# H1音響評価 ' + plan['mode'], '', context, '',
             '音響分布、注釈一致、参照音楽との類似性を別々に評価する。画像適合性や主観的音楽品質の証明、総合点ではない。', '',
             '主評価（集合FADと画像単位指標は統合しない）', '',
             '|方式|FAD-VGGish ↓|Target VA距離 ↓|Reference VA距離 ↓|CLAP Audio–Audio ↑|Audio–Tags ↑|Audio–Caption ↑|',
             '|---|---:|---:|---:|---:|---:|---:|']
    def cell(metric, method):
        v = statistics.get(metric, {}).get('methods', {}).get(method)
        return f"{v['mean']:.5f}" if v else '未評価'
    for method in METHODS:
        fv = fad['vggish'].get('methods', {}).get(method, {}).get('value')
        lines.append('| ' + METHOD_NAMES[method] + ' | ' + (f'{fv:.5f}' if fv is not None else '未評価') + ' | ' + ' | '.join(cell(k, method) for k in
            ('target_va_distance', 'reference_va_distance', 'clap_audio_reference_cosine', 'clap_audio_text_music_tags', 'clap_audio_text_music_caption')) + ' |')
    lines += ['', '補助評価（楽器Recall@5は注釈陽性数によるmicro。画像平均はstatisticsに別保存）', '',
              '|方式|FAD-CLAP ↓|Genre strict Top-5 ↑|Genre family Top-5 ↑|Instrument strict Micro Recall@5 ↑|Instrument family Micro Recall@5 ↑|PaSST KL ↓|',
              '|---|---:|---:|---:|---:|---:|---:|']
    supplementary = []
    primary = []
    for method in METHODS:
        fv = fad['clap_music'].get('methods', {}).get(method, {}).get('value')
        micro = [tags.get(method, {}).get('instrument_' + definition, {}).get('micro', {}).get('recall@5') for definition in ('strict', 'family')]
        lines.append('| ' + METHOD_NAMES[method] + ' | ' + (f'{fv:.5f}' if fv is not None else '未評価') + ' | ' +
                     ' | '.join([cell('genre_strict_any_hit@5', method), cell('genre_family_any_hit@5', method)] +
                                [f'{v:.5f}' if v is not None else '未評価' for v in micro] + [cell('passt_kl_reference_to_generated', method)]) + ' |')
        def mean(k): return statistics.get(k, {}).get('methods', {}).get(method, {}).get('mean')
        primary.append({'method': method, 'fad_vggish': fad['vggish'].get('methods', {}).get(method, {}).get('value'),
                        **{k: mean(k) for k in ('target_va_distance', 'reference_va_distance', 'clap_audio_reference_cosine', 'clap_audio_text_music_tags', 'clap_audio_text_music_caption')}})
        supplementary.append({'method': method, 'fad_clap_music': fv, 'genre_strict_top5': mean('genre_strict_any_hit@5'),
            'genre_family_top5': mean('genre_family_any_hit@5'), 'instrument_strict_micro_recall5': micro[0],
            'instrument_family_micro_recall5': micro[1], 'passt_kl': mean('passt_kl_reference_to_generated'), 'mood_score': mean('mood_positive_score')})
    csv_file(out / 'primary.csv', primary)
    csv_file(out / 'supplementary.csv', supplementary)
    lines += ['', 'Referenceの注釈一致を分類器の妥当性確認として保存。VAは目標とReference推定値を区別し、CLAPは全方式共通のmusic_tags／music_captionを使用。',
              'PilotのFADは小標本の接続診断値であり方式優劣の根拠にしない。Genre/InstrumentのPrecision・F1は不完全注釈への一致の代理値。',
              '画像ごとの平均・中央値・標準偏差、注釈グループbootstrap95% CI、方式間対応差、ジャンル／感情別集計はmetrics.json。FADは集合特徴分布で別集計。',
              'PaSSTはAudioCraft互換Softmax surrogate、reference→generated、epsilon=1e-6。総合点や未実施指標のゼロ補完は行わない。',
              'Genre/Instrument strictは対応注釈のみの条件付き補助評価。familyは異なるクラス数・分母の粗粒度max proxyであり細粒度識別精度ではない。Any-hitと陽性全体のRecallを区別する。',
              '閾値Precision/Recall/F1および旧classificationは診断用。未注釈予測を真のFalse Positiveと解釈しない。Lead/Supportingは注釈上の役割の存在検出。',
              'FADは知覚音質を直接保証せず、空間間の絶対値比較はしない。公式FADtkとの完全一致は未検証。FAD-CLAPとCLAPは共通モデルで独立証拠ではない。',
              'DEAMはスケール変更・較正なし。VAの中央圧縮を分布と相関で確認する。CLAPは画像適合性そのものではなく、Direct-TextのAudio–Tagsは教師との独立性に制約がある。',
              '', '詳細CSV: per_sample.csv。図: figures/。設定・モデルSHA: metrics.jsonのcontract。']
    (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    # Only the first real evaluation creates the requested primary report.
    # Reaggregation always writes a fresh numbered directory.
    if n == 1 and not analysis_name and aggregation_config is None and plan.get('real_evaluation'):
        report = absolute(c['reports'][plan['mode']])
        with report.open('x', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n\n詳細出力: ' + str(out) + '\n')
    return out


def distribution(values):
    x = np.asarray(values, float)
    return {'n': len(x), 'mean': float(x.mean()), 'std': float(x.std()),
            'min': float(x.min()), 'max': float(x.max()),
            'p05': float(np.percentile(x, 5)), 'median': float(np.median(x)), 'p95': float(np.percentile(x, 95))}
