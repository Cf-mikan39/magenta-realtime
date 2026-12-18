"""AGENTS23 taxonomies, adopted without fitting or changing feature extraction."""
from collections import Counter
import numpy as np
from evaluation.h1.common import read, absolute
from evaluation.h1.tag_review.statistics import projected, target, individual
from .numerics import unit, classification


def validate(c):
    maps = {}
    for kind, path in c.get('tag_taxonomy_files', {}).items():
        t = read(absolute(path))
        native = read(absolute(c['models']['essentia_tags']['metadata'][kind]))['classes']
        if t['native_classes'] != native or t['strict']['classes'] != native:
            raise ValueError('Taxonomy/native model label order mismatch: ' + kind)
        for definition in ('strict', 'family'):
            classes = t[definition]['classes']
            if len(set(classes)) != len(classes):
                raise ValueError('Duplicate taxonomy class')
            if any(label not in classes for m in t[definition]['mappings'].values() for label in m['labels']):
                raise ValueError('Mapping outside taxonomy')
        members = t['family']['members']
        if set(members) != set(t['family']['classes']) or any(not v or any(x not in native for x in v) for v in members.values()):
            raise ValueError('Invalid family max-pooling members')
        maps[kind] = t
    return maps


def sample(source, features, reference, c):
    scores, details = {}, {}
    for kind, t in c.get('tag_taxonomies', {}).items():
        for definition in ('strict', 'family'):
            key = kind + '_' + definition
            labels = t[definition]['classes']
            native = features[kind + '_scores']
            s = projected(native, t, definition)
            ref = projected(reference[kind + '_scores'], t, definition)
            p, unknown = target(source['annotation'], kind, t, definition)
            raw = ([source['annotation']['genre']] if kind == 'genre' else
                   source['annotation']['lead_instruments'] + source['annotation']['supporting_instruments'])
            r = individual(s, p)
            d = r | {'unmapped_annotations': unknown, 'annotation_occurrences': len(raw),
                     'mapped_annotation_occurrences': len(raw) - len(unknown),
                     'positives': p, 'classes': labels, 'scores': s.tolist(), 'roles': {}}
            for name in ('positive_score', 'mean_rank', 'rank_percentile', 'any_hit@1', 'any_hit@3', 'any_hit@5', 'recall@3', 'recall@5', 'recall@10'):
                scores[key + '_' + name] = r.get(name)
            scores[key + '_reference_score_cosine'] = float(unit(s) @ unit(ref)) if np.linalg.norm(s) and np.linalg.norm(ref) else None
            scores[key + '_positive_score_minus_reference'] = float(s[p].mean() - ref[p].mean()) if p else None
            for role in (('lead', 'supporting') if kind == 'instrument' else ()):
                rp, ru = target(source['annotation'], kind, t, definition, role)
                rr = individual(s, rp)
                d['roles'][role] = rr | {'unmapped_annotations': ru, 'positives': rp}
                for name in ('positive_score', 'recall@3', 'recall@5', 'recall@10', 'any_hit@5'):
                    scores[key + '_' + role + '_' + name] = rr.get(name)
            details[key] = d
    return scores, details


def aggregate(rows, c):
    """Continuous/top-k supplementary statistics; thresholds remain diagnostic."""
    output = {}
    for method in sorted({r['method'] for r in rows}):
        rr = [r for r in rows if r['method'] == method]
        output[method] = {}
        for key in rr[0].get('tag_details', {}):
            all_d = [(r, r['tag_details'][key]) for r in rr]
            eligible = [(r, d) for r, d in all_d if d['supported']]
            labels = all_d[0][1]['classes']
            positives = sum(d['positive_count'] for _, d in eligible)
            raw = sum(d['annotation_occurrences'] for _, d in all_d)
            mapped = sum(d['mapped_annotation_occurrences'] for _, d in all_d)
            per_class = {}
            for j, label in enumerate(labels):
                subset = [(r, d) for r, d in eligible if j in d['positives']]
                per_class[label] = {'support_images': len(subset), 'support_groups': len({r['annotation_group_id'] for r, _ in subset}),
                    'positive_score': float(np.mean([d['scores'][j] for _, d in subset])) if subset else None,
                    **{f'recall@{k}': float(np.mean([j in np.argsort(-np.asarray(d['scores']), kind='stable')[:k] for _, d in subset])) if subset else None for k in (1, 3, 5, 10)}}
            thresholds = []
            for threshold in c['classification']['diagnostic_thresholds']:
                stats = [classification(d['scores'], d['positives'], threshold) for _, d in eligible]
                tp = sum(s['tp'] for s in stats); fp = sum(s['fp'] for s in stats); fn = sum(s['fn'] for s in stats)
                thresholds.append({'threshold': threshold, 'annotation_hits': tp, 'annotation_positives': positives,
                    'annotation_based_precision_proxy': tp / (tp + fp) if tp + fp else (0. if eligible else None),
                    'annotation_based_recall_micro': tp / positives if positives else None,
                    'annotation_based_f1_proxy': 2 * tp / (2 * tp + fp + fn) if positives else None,
                    'unannotated_predictions_on_supported_rows': fp,
                    'prediction_count_all_rows': sum(int((np.asarray(d['scores']) >= threshold).sum()) for _, d in all_d)})
            result = {'images': len(rr), 'groups': len({r['annotation_group_id'] for r in rr}),
                'eligible_images': len(eligible), 'eligible_groups': len({r['annotation_group_id'] for r, _ in eligible}),
                'supported_image_fraction': len(eligible) / len(rr), 'class_count': len(labels),
                'mapped_annotation_occurrences': mapped, 'annotation_occurrences': raw,
                'annotation_coverage': mapped / raw if raw else None, 'deduplicated_positive_occurrences': positives,
                'unmapped_annotations': dict(Counter(x for _, d in all_d for x in d['unmapped_annotations'])),
                'micro': {f'recall@{k}': sum(d[f'hits@{k}'] for _, d in eligible) / positives if positives else None for k in (1, 3, 5, 10)},
                'per_class': per_class, 'threshold_diagnostics': thresholds,
                'note': 'Conditional on supported annotations. Incomplete annotations: unannotated predictions are not verified false positives. Family max-pooling is a coarser proxy; denominators/classes differ.'}
            result['by_muse_genre'] = {}
            for genre in sorted({r['genre'] for r in rr}):
                subset = [(r, d) for r, d in eligible if r['genre'] == genre]
                result['by_muse_genre'][genre] = {'images': sum(r['genre'] == genre for r in rr), 'eligible': len(subset),
                    **{m: float(np.mean([d[m] for _, d in subset])) if subset else None for m in ('positive_score', 'any_hit@5', 'recall@5')}}
            result['roles'] = {}
            for role in ('lead', 'supporting') if key.startswith('instrument') else ():
                dd = [(r, d['roles'][role]) for r, d in all_d if d['roles'][role]['supported']]
                n = sum(d['positive_count'] for _, d in dd)
                result['roles'][role] = {'eligible_images': len(dd), 'eligible_groups': len({r['annotation_group_id'] for r, _ in dd}),
                    'positive_occurrences': n, 'positive_score': float(np.mean([d['positive_score'] for _, d in dd])) if dd else None,
                    **{f'micro_recall@{k}': sum(d[f'hits@{k}'] for _, d in dd) / n if n else None for k in (3, 5, 10)},
                    'meaning': 'Annotated role presence, not classifier role recognition'}
            output[method][key] = result
    return output
