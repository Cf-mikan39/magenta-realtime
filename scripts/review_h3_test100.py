#!/usr/bin/env python3
"""Offline Test100 descriptive analysis; never infer, tune or extend the Test set."""
import collections
import itertools
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from evaluation.h3.common import checked, read, digest, publish
from evaluation.h3.report import bootstrap

RUN = ROOT/'outputs/evaluation/h3_stability_20261214_02/test100'
OUT = RUN.parent/'test100_review_20261215'
LABELS = {'V1': 'Gemini', 'V2': 'Gemma', 'V3': 'Qwen', 'D1': 'Direct-Audio CLIP',
          'D2': 'Direct-Audio ImageBind', 'D3': 'Direct-Text CLIP', 'D4': 'Direct-Text ImageBind'}
FIELDS = ['embedding_jitter', 'rvq_flip_rate', 'any_flip', 'rvq_exact_match',
          'reconstruction6_jitter', 'norm_ratio', 'tag_jaccard', 'tag_set_exact']


def summarize(rows):
    result = {f: float(np.mean([r[f] for r in rows])) for f in FIELDS if f in rows[0]}
    result['per_level_flip'] = np.mean([r['per_level_flip'] for r in rows], axis=0).tolist()
    result['images'] = len({r['image_id'] for r in rows})
    result['groups'] = len({r['group_id'] for r in rows})
    result['conditions'] = len(rows)
    return result


def main():
    completion = checked(RUN/'complete.json'); plan = checked(RUN/'plan.json')
    analysis = Path(completion['analysis'])
    if digest(analysis/'results.json') != checked(RUN/'report_stage.json')['results_sha']:
        raise ValueError('Original aggregate changed')
    result = read(analysis/'results.json'); records = result['records']
    assert completion['status'] == 'complete' and completion['jobs_per_method'] == 2710
    assert len(records) == 18270 and len(plan['jobs']) == 2710
    methods = plan['methods']; c = plan['contract']['config']
    for row in records:
        assert all(np.isfinite(value) for value in row.values() if isinstance(value, (int, float)))
    summary = {'scope': 'Post-Test descriptive analysis only; no inference, tuning or automatic expansion.',
        'run': str(RUN), 'completion_sha256': digest(RUN/'complete.json'),
        'results_sha256': digest(analysis/'results.json'), 'script_sha256': digest(__file__),
        'contract_fingerprint': plan['contract']['fingerprint'], 'labels': LABELS,
        'total_saved_conditions': len(methods)*len(plan['jobs']), 'jobs_per_method': len(plan['jobs']),
        'methods': {}, 'overall_paired_differences': [], 'extension': {},
        'statistics_note': 'Average 21 primary conditions within each original image first; annotation-group bootstrap (2000, seed 20261214), unadjusted 95% CIs. Overall summaries supplement original per-cell CIs.'}
    image_means = {}
    clean_jobs = [j for j in plan['jobs'] if j['kind'] == 'clean']
    for m in methods:
        primary = [r for r in records if r['method'] == m and r['group'] == 'primary']
        aux = [r for r in records if r['method'] == m and r['group'] == 'auxiliary']
        assert len(primary) == 2100 and len(aux) == 510
        by_image = collections.defaultdict(list)
        for row in primary: by_image[row['image_id']].append(row)
        averaged = []
        for image_id, rows in by_image.items():
            assert len(rows) == 21
            averaged.append({'image_id': image_id, 'group_id': rows[0]['group_id'],
                **{f: float(np.mean([r[f] for r in rows])) for f in FIELDS if f in rows[0]}})
        image_means[m] = {row['image_id']: row for row in averaged}
        info = {'primary': summarize(primary), 'auxiliary': summarize(aux),
            'overall_ci95': {f: bootstrap(averaged, f, c['statistics']['bootstrap_repeats'], c['statistics']['seed'])
                for f in FIELDS if f in averaged[0]},
            'severity': {str(s): summarize([r for r in primary if r['severity'] == s]) for s in [1, 3, 5]},
            'primary_by_augmentation': {a: summarize([r for r in primary if r['augmentation'] == a]) for a in c['primary']},
            'raw_files': len(list((RUN/'raw'/m).glob('*.json'))),
            'style_files': len(list((RUN/'styles'/m).glob('*.json')))}
        assert info['raw_files'] == info['style_files'] == 2710
        clean = [checked(RUN/'styles'/m/(j['key']+'.json')) for j in clean_jobs]
        z = np.asarray([s['embedding'] for s in clean], dtype=np.float64)
        assert z.shape == (100, 768) and np.isfinite(z).all()
        norms = np.linalg.norm(z, axis=1); assert (norms > 1e-12).all()
        similarity = (z/norms[:, None]) @ (z/norms[:, None]).T
        info['clean_diversity'] = {'unique_rvq6': len({tuple(s['rvq6']) for s in clean}),
            'embedding_norm_range': [float(norms.min()), float(norms.max())],
            'mean_pairwise_cosine': float(similarity[np.triu_indices(100, 1)].mean())}
        if m.startswith('V'):
            audit = [r for r in result['tag_audit'] if r['method'] == m]
            info['tags'] = {'first5_applied': sum(r['first5_applied'] for r in audit),
                'repeated_fields_outputs': sum(r['repeated_tag_fields'] > 0 for r in audit),
                'unique_count_histogram': dict(collections.Counter(r['unique_tag_count'] for r in audit)),
                'examples_one_tag': []}
            versions = collections.Counter(); attempts = 0
            for j in plan['jobs']:
                item = checked(RUN/'raw'/m/(j['key']+'.json'))['item']
                response = item['provider_response']
                attempts += len(response['attempts'])
                version = response.get('response', {}).get('model_version')
                versions[str(version)] += 1
                if len(item['tags']) == 1 and len(info['tags']['examples_one_tag']) < 3:
                    info['tags']['examples_one_tag'].append({'image': j['image'], 'raw': item['raw'], 'tags': item['tags']})
            info['saved_provider_attempt_entries'] = attempts
            info['model_version_histogram'] = dict(versions)
        summary['methods'][m] = info
    for a, b in itertools.combinations(methods, 2):
        rows = []
        for image_id, row in image_means[a].items():
            other = image_means[b][image_id]
            rows.append({'group_id': row['group_id'],
                **{f: row[f]-other[f] for f in ['embedding_jitter', 'rvq_flip_rate']}})
        summary['overall_paired_differences'].append({'pair': a+'-'+b,
            **{f: bootstrap(rows, f, c['statistics']['bootstrap_repeats'], c['statistics']['seed'])
               for f in ['embedding_jitter', 'rvq_flip_rate']}})
    cells = [s for s in result['statistics'] if s['group'] == 'primary']
    criteria = c['extension']; summary['extension']['frozen_criteria'] = criteria
    for field, limit in [('embedding_jitter', criteria['jitter_ci_width']), ('rvq_flip_rate', criteria['flip_ci_width'])]:
        exceeded = [{'method': s['method'], 'augmentation': s['augmentation'], 'severity': s['severity'],
            'ci_width': s['metrics'][field]['ci95'][1]-s['metrics'][field]['ci95'][0]}
            for s in cells if s['metrics'][field]['ci95'][1]-s['metrics'][field]['ci95'][0] > limit]
        summary['extension'][field] = {'exceeded_cells': len(exceeded), 'total_primary_cells': len(cells),
            'counts_by_method': dict(collections.Counter(s['method'] for s in exceeded)), 'cells': exceeded}
    summary['extension']['minimum_observed_groups'] = min(s['metrics']['embedding_jitter']['groups'] for s in cells)
    summary['extension']['criterion_met'] = any(summary['extension'][f]['exceeded_cells'] for f in ['embedding_jitter', 'rvq_flip_rate'])
    summary['extension']['next_prefix_if_user_runs'] = 150
    summary['extension']['new_gemini_jobs_for_next_prefix'] = 50*22
    summary['extension']['inference_executed_by_review'] = False
    queue = RUN.parent/'gemini_queue'
    events = [json.loads(l) for l in (queue/'events.jsonl').read_text().splitlines()]
    state = read(queue/'state.json')
    summary['gemini_queue'] = {'physical_requests': state['physical_requests'],
        'event_counts': dict(collections.Counter(e['event'] for e in events)),
        'failure_http_status': dict(collections.Counter(str(e.get('http_status')) for e in events if 'failure' in e['event'])),
        'in_flight_key': state.get('in_flight_key'),
        'pacing_changes': [e for e in events if e['event'] == 'pacing_override'],
        'missing_outcome_audits': len(list((queue/'interrupted_requests').glob('*.json'))),
        'no_cost_estimate': 'Do not infer actual billing from request count; tier/key changed and pricing is not registered.'}
    summary['examples'] = {'tags_changed_rvq_unchanged_count': sum(r.get('tag_set_exact') == 0 and r['rvq_flip_rate'] == 0 for r in records),
        'jitter_below_0_001_and_any_flip': {m: sum(r['embedding_jitter'] < .001 and r['any_flip'] for r in records if r['method'] == m and r['group'] == 'primary') for m in methods}}
    assert set(summary['examples']['jitter_below_0_001_and_any_flip']) == set(methods)
    OUT.mkdir(exist_ok=True)
    publish(OUT/'summary.json', summary)
    print('Saved:', OUT/'summary.json')
    for m, info in summary['methods'].items():
        print(m, json.dumps({'primary': info['primary'], 'ci95': {f: info['overall_ci95'][f]['ci95'] for f in ['embedding_jitter', 'rvq_flip_rate']},
            'clean_diversity': info['clean_diversity'], 'model_versions': info.get('model_version_histogram')}, ensure_ascii=False))
    print('Overall paired differences:')
    for row in summary['overall_paired_differences']:
        if row['pair'] in ['V1-V2', 'V2-V3', 'D1-D2', 'D1-D3', 'D2-D4', 'D1-D4']:
            print(row['pair'], {f: (row[f]['mean'], row[f]['ci95']) for f in ['embedding_jitter','rvq_flip_rate']})
    print('Examples:', summary['examples'])
    print('Gemini:', summary['gemini_queue'])


if __name__ == '__main__':
    main()
