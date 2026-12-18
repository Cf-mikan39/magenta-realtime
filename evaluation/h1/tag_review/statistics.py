"""Annotation-based diagnostics; unsupported annotations never become negatives."""
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import rankdata
from evaluation.h1.metrics.numerics import summary, unit
from .data import annotations, SEED


def projected(native, taxonomy, definition):
    if definition != 'family':
        return np.asarray(native, float)
    names = taxonomy['native_classes']
    return np.asarray([max(native[names.index(c)] for c in taxonomy['family']['members'][f]) for f in taxonomy['family']['classes']])


def target(row, kind, taxonomy, definition, role='all'):
    mapping = taxonomy[definition]
    raw = annotations(row, kind, role)
    labels = sorted({c for name in raw for c in mapping['mappings'].get(name, {}).get('labels', [])})
    return [mapping['classes'].index(c) for c in labels], [name for name in raw if not mapping['mappings'].get(name, {}).get('labels')]


def individual(scores, positives):
    s = np.asarray(scores, float)
    if s.ndim != 1 or not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
        raise ValueError('Expected finite native/family Sigmoid scores')
    rank = rankdata(-s, method='average')
    order = np.argsort(-s, kind='stable')
    if not positives:
        return {'supported': False, 'positive_count': 0}
    p = np.asarray(sorted(set(positives)))
    result = {'supported': True, 'positive_count': len(p), 'positive_score': float(s[p].mean()),
              'mean_rank': float(rank[p].mean()), 'best_rank': float(rank[p].min()),
              'rank_percentile': float((1 - (rank[p] - 1) / (len(s) - 1)).mean())}
    for k in (1, 3, 5, 10):
        hits = sum(j in set(order[:k]) for j in p)
        result.update({f'hits@{k}': hits, f'any_hit@{k}': float(hits > 0), f'recall@{k}': hits / len(p)})
    return result


def summarize(values, groups):
    return summary(values, groups, repeats=2000, seed=SEED) if values else None


def analyze(rows, features, maps, definitions=('strict', 'family', 'legacy')):
    result, samples = {}, []
    for kind in ('genre', 'instrument'):
        taxonomy = maps[kind]
        for definition in definitions:
            classes = taxonomy[definition]['classes']
            scores = np.asarray([projected(features[r['id']][kind + '_scores'], taxonomy, definition) for r in rows])
            positives = [target(r, kind, taxonomy, definition)[0] for r in rows]
            key = kind + '/' + definition
            detail, by_class = [], defaultdict(list)
            for i, row in enumerate(rows):
                p, unknown = target(row, kind, taxonomy, definition)
                stat = individual(scores[i], p)
                stat.update(id=row['id'], group_id=row['group_id'], genre=row['genre'], partition=row['partition'], kind=kind, definition=definition,
                            unmapped_annotations=unknown, mapped_labels=[classes[j] for j in p],
                            annotation_scores={classes[j]: float(scores[i,j]) for j in p},
                            annotation_ranks={classes[j]: float(rankdata(-scores[i], method='average')[j]) for j in p},
                            top10=[{'label': classes[j], 'score': float(scores[i,j])} for j in np.argsort(-scores[i],kind='stable')[:10]])
                # Donors have a different group AND different target annotation set.
                donors = [j for j, other in enumerate(rows) if other['group_id'] != row['group_id'] and positives[j] and set(positives[j]) != set(p)]
                if p and donors:
                    control = float(scores[np.ix_(donors,p)].mean())
                    stat.update(nonmatching_score=control, paired_minus_nonmatching=stat['positive_score'] - control)
                    control_order = np.argsort(-scores[donors],axis=1,kind='stable')[:,:5]
                    control_hits = np.isin(control_order,p).sum(axis=1)
                    stat['any_hit@5_paired_minus_nonmatching'] = stat['any_hit@5'] - float(np.mean(control_hits>0))
                    stat['recall@5_paired_minus_nonmatching'] = stat['recall@5'] - float(np.mean(control_hits/len(p)))
                if kind == 'instrument':
                    for role in ('lead', 'supporting'):
                        pp, _ = target(row, kind, taxonomy, definition, role)
                        role_stat = individual(scores[i], pp)
                        if pp:
                            for metric in ('positive_score', 'any_hit@5', 'recall@3', 'recall@5', 'recall@10'):
                                stat[role + '_' + metric] = role_stat[metric]
                            stat[role + '_positive_count'] = role_stat['positive_count']
                            stat[role + '_hits@5'] = role_stat['hits@5']
                ranks = rankdata(-scores[i],method='average')
                for j in p:
                    by_class[classes[j]].append({'id': row['id'], 'group_id': row['group_id'], 'score': float(scores[i,j]), 'rank': float(ranks[j]),
                                                **{f'hit@{k}': float(j in np.argsort(-scores[i],kind='stable')[:k]) for k in (1,3,5,10)}})
                detail.append(stat)
            eligible = [r for r in detail if r['supported']]
            numeric = sorted({k for r in eligible for k,v in r.items() if isinstance(v,(int,float)) and k not in ('positive_count','supported')})
            metrics = {}
            for metric in numeric:
                rr = [r for r in eligible if metric in r]
                metrics[metric] = summarize([r[metric] for r in rr], [r['group_id'] for r in rr])
            count = sum(r['positive_count'] for r in eligible)
            micro = {f'recall@{k}': sum(r[f'hits@{k}'] for r in eligible) / count if count else None for k in (1,3,5,10)}
            thresholds = []
            for threshold in (.05,.1,.15,.2,.3,.4,.5):
                counts = (scores >= threshold).sum(axis=1)
                tp = sum(int((scores[i,p] >= threshold).sum()) for i,p in enumerate(positives))
                predicted_eligible = sum(int(counts[i]) for i,p in enumerate(positives) if p)
                thresholds.append({'threshold':threshold, 'prediction_count_mean':float(counts.mean()), 'prediction_count_median':float(np.median(counts)),
                                   'zero_predictions':int((counts==0).sum()), 'annotation_hits':tp, 'annotation_positives':count,
                                   'annotation_recall_micro':tp/count if count else None,
                                   'unannotated_predictions_on_supported_rows':predicted_eligible-tp,
                                   'per_class':{c:{'support':len(by_class.get(c,[])),
                                                   'annotated_hits':sum(x['score']>=threshold for x in by_class.get(c,[])),
                                                   'predicted_all':int((scores[:,j]>=threshold).sum())} for j,c in enumerate(classes)}})
            per_class = {}
            for c, values in by_class.items():
                per_class[c] = {'support':len(values), 'groups':len({r['group_id'] for r in values}),
                                'score':summarize([r['score'] for r in values],[r['group_id'] for r in values]),
                                'mean_rank':float(np.mean([r['rank'] for r in values])),
                                **{f'recall@{k}':float(np.mean([r[f'hit@{k}'] for r in values])) for k in (1,3,5,10)}}
            by_genre = {}
            for genre in sorted({r['genre'] for r in detail}):
                rr = [r for r in eligible if r['genre']==genre]
                by_genre[genre] = {'images':sum(r['genre']==genre for r in detail), 'eligible':len(rr),
                                   'positive_score':float(np.mean([r['positive_score'] for r in rr])) if rr else None,
                                   'any_hit@5':float(np.mean([r['any_hit@5'] for r in rr])) if rr else None,
                                   'recall@5':float(np.mean([r['recall@5'] for r in rr])) if rr else None,
                                   'mean_rank':float(np.mean([r['mean_rank'] for r in rr])) if rr else None}
            result[key] = {'images':len(rows), 'groups':len({r['group_id'] for r in rows}), 'eligible':len(eligible),
                           'eligible_groups':len({r['group_id'] for r in eligible}), 'class_count':len(classes),
                           'mapped_positive_occurrences':count, 'unmapped_annotation_occurrences':sum(len(r['unmapped_annotations']) for r in detail),
                           'metrics':metrics, 'micro':micro, 'thresholds':thresholds, 'per_class':per_class, 'by_muse_genre':by_genre,
                           'prediction_top1_distribution':dict(Counter(classes[np.argmax(s)] for s in scores)),
                           'positive_score_distribution':np.concatenate([scores[i,p] for i,p in enumerate(positives) if p]).tolist() if eligible else [],
                           'role_note':'Lead/supporting annotations measure presence only; no role detection',
                           'negative_note':'Different annotation sets/groups are comparison controls, not verified absent instruments or wrong music.'}
            if kind=='instrument':
                result[key]['role_micro_recall@5'] = {role: sum(r.get(role+'_hits@5',0) for r in eligible)/sum(r.get(role+'_positive_count',0) for r in eligible)
                                                      if sum(r.get(role+'_positive_count',0) for r in eligible) else None for role in ('lead','supporting')}
            samples.extend(detail)
    return {'summary':result,'per_sample':samples}


def sensitivity_difference(rows, baseline_features, variant_features, maps):
    """Matched source IDs only. Group bootstrap; no best interval per source."""
    output = {}
    for kind in ('genre','instrument'):
        for definition in ('strict','family'):
            values = defaultdict(list)
            for row in rows:
                p,_ = target(row,kind,maps[kind],definition)
                a = projected(baseline_features[row['id']][kind+'_scores'], maps[kind], definition)
                b = projected(variant_features[row['id']][kind+'_scores'], maps[kind], definition)
                sa,sb = individual(a,p),individual(b,p)
                values['top1_changed'].append((float(np.argmax(a)!=np.argmax(b)),row['group_id']))
                if not p:
                    continue
                for metric in ('positive_score','mean_rank','any_hit@3','any_hit@5','recall@3','recall@5','recall@10','rank_percentile'):
                    values[metric].append((sb[metric]-sa[metric],row['group_id']))
            output[kind+'/'+definition] = {k:summarize([v for v,g in pairs],[g for v,g in pairs]) for k,pairs in values.items()}
    return output


def relative_pilot(records, features):
    refs = sorted([r for r in records if r['method']=='Reference'],key=lambda r:r['image_id'])
    result = {}
    for kind in ('genre','instrument'):
        ref = unit([features[r['sample_id']][kind+'_scores'] for r in refs])
        for method in ('D1','D2','D3','D4'):
            by = {r['image_id']:r for r in records if r['method']==method}
            gen = unit([features[by[r['image_id']]['sample_id']][kind+'_scores'] for r in refs])
            matrix = gen @ ref.T
            delta=[]
            for i,r in enumerate(refs):
                candidates=[j for j,q in enumerate(refs) if q['annotation_group_id']!=r['annotation_group_id']]
                delta.append(float(matrix[i,i]-matrix[i,candidates].mean()))
            groups=[r['annotation_group_id'] for r in refs]
            result[kind+'/'+method] = {'paired_cosine':summarize(np.diag(matrix).tolist(),groups),
                                     'paired_minus_nonmatching':summarize(delta,groups),
                                     'note':'Existing observed Calibration Pilot10 only; no new generated audio or Audit model selection.'}
    return result
