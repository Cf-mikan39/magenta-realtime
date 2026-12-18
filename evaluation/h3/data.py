"""Fixed Test permutation from the original 625-image audit; no Test decoding."""
from collections import Counter
import numpy as np
from evaluation.h3.common import absolute, publish, checked, digest, identity


def selection(c, registration):
    rows = sorted(registration['dataset']['sets']['main'], key=lambda r: r['id'])
    if len(rows) != 625 or len({r['id'] for r in rows}) != 625 or any(r['split'] != 'test' for r in rows):
        raise ValueError('Expected original Test625, including the short-reference case')
    order = np.random.default_rng(c['seed']).permutation(625).tolist()
    ordered = [rows[i] for i in order]
    source = {'h1_registration_sha': digest(absolute(c['h1_registration'])),
              'h1_dataset_fingerprint': registration['dataset']['fingerprint']}
    manifest = {'schema': 'h3_test_permutation_v1', 'seed': c['seed'], 'rng': 'numpy PCG64 default_rng',
                'source': source, 'sorted_source_ids': [r['id'] for r in rows], 'permutation': order,
                'ordered_rows': ordered, 'initial_count': c['test_initial_images'],
                'auxiliary_count': c['test_auxiliary_images'], 'extension_criteria': c['extension'],
                'selection_uses_h1_scores': False, 'test_images_decoded': 0}
    root = absolute(c['output']) / 'selection'
    publish(root / 'permutation.json', manifest)
    for n in [100, 150, 200]:
        selected = ordered[:n]
        publish(root / ('test' + str(n) + '.json'), {'count': n, 'rows': selected, 'source': source,
                'seed': c['seed'], 'prefix_of_same_permutation': True,
                'descriptive_distribution': {'groups': len({r['group_id'] for r in selected}),
                    'genre': dict(Counter(r['genre'] for r in selected)),
                    'mean_valence': float(np.mean([r['valence'] for r in selected])),
                    'mean_arousal': float(np.mean([r['arousal'] for r in selected]))}})
    return ordered
