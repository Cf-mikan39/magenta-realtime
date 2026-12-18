"""Artificial audio and explicit mock models ONLY; no real Test evaluation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from evaluation.h1.common import atomic, read, digest, identity, METHODS
from evaluation.h1.metrics import numerics as n
from evaluation.h1.metrics.audio import prepare
from evaluation.h1.metrics.pipeline import config, cached, contract, worker, evaluate, freeze
from evaluation.h1.metrics.reports import aggregate, sample_metrics
from evaluation.h1.metrics.inputs import annotation, source_manifest


class Numerics(unittest.TestCase):
    def test_fad_identity_shift_and_singular(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        self.assertAlmostEqual(n.frechet(x, x), 0.)
        self.assertAlmostEqual(n.frechet(x, x + 2), 12.)
        with self.assertRaises(ValueError): n.frechet(x[:1], x)

    def test_musicgen_kl_direction_not_sigmoid_normalization(self):
        p, q = np.array([.9, .1]), np.array([.2, .8])
        self.assertAlmostEqual(n.musicgen_kl(p, q), float(sum(p * (np.log(p) - np.log(q + 1e-6)))))
        self.assertNotAlmostEqual(n.musicgen_kl(p, q), n.musicgen_kl(q, p))
        with self.assertRaises(ValueError): n.musicgen_kl([.2, .3], q)

    def test_va_scale_axes_no_double_normalization(self):
        v = n.va_metrics([1, 9], [9, 1])
        self.assertAlmostEqual(v['normalized_distance'], np.sqrt(2))
        self.assertEqual(v['valence_abs_error'], 8)
        self.assertIsNone(n.correlation([1, 1], [1, 2]))

    def test_partial_multilabel_and_unknown(self):
        r = n.classification([.8, .9, .1], [0, 2])
        self.assertEqual((r['tp'], r['fp'], r['fn']), (1, 1, 1))
        self.assertEqual(r['recall'], .5)
        self.assertIsNone(n.classification([.5], [])['positive_score'])

    def test_group_bootstrap_and_seed_average(self):
        rows = [{'image_id': str(i), 'method': m, 'annotation_group_id': str(i // 2), 'score': i + delta + seed}
                for i in range(4) for m, delta in [('V1', 0), ('D1', 3)] for seed in (0, 2)]
        r = n.paired(rows, 'score', repeats=25)
        self.assertEqual(r['methods']['D1']['images'], 4)
        self.assertEqual(r['methods']['D1']['annotation_groups'], 2)
        self.assertEqual(r['paired_differences']['D1-V1']['ci95_group_bootstrap'], [3., 3.])

    def test_retrieval_group_ties_and_shuffle(self):
        q = [[1, 0], [1, 0], [0, 1]]
        r = n.retrieval(q, q, ['a', 'a', 'b'])
        self.assertEqual(r['strict_rank'], [1.5, 1.5, 1.])
        self.assertEqual(r['group_rank'], [1., 1., 1.])
        self.assertLess(np.mean(r['shuffled_cosine']), np.mean(r['paired_cosine']))


class AudioAndCache(unittest.TestCase):
    def test_float_preservation_fixed_gain_range_and_sha(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'a.wav'
            sf.write(p, np.full((2000, 2), 2., np.float32), 100, subtype='FLOAT')
            sha = digest(p)
            policy = {'start_seconds': 0, 'seconds': 20, 'gain': .125, 'max_model_input_peak': 1.}
            a, diagnostic = prepare(p, sha, policy, 160)
            self.assertEqual(len(a), 3200)
            self.assertEqual(diagnostic['original_interval']['abs_gt1_fraction'], 1.)
            self.assertEqual(digest(p), sha)
            with self.assertRaises(ValueError): prepare(p, sha, policy | {'gain': 1.}, 100)
            with self.assertRaises(ValueError): prepare(p, 'wrong', policy, 100)
            with self.assertRaises(ValueError): prepare(p, sha, policy | {'seconds': 21}, 100)

    def test_cache_exact_reuse_invalidation_and_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            calls = []
            def produce(): calls.append(1); return {'x': np.ones((2, 3))}, {'mock': True}
            path = Path(td)
            value = cached(path, identity({'audio': 'a', 'model': 'm', 'gain': 1}), produce)
            cached(path, value['key'], produce)
            self.assertEqual(len(calls), 1)
            cached(path, identity({'audio': 'a', 'model': 'm', 'gain': .5}), produce)
            self.assertEqual(len(calls), 2)
            Path(value['arrays']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError): cached(path, value['key'], produce)

    def test_annotation_parser_safe(self):
        row = {'lead_instruments': "['Piano']", 'supporting_instruments': '[]'}
        self.assertEqual(annotation(row)['lead_instruments'], ['Piano'])
        with self.assertRaises((ValueError, SyntaxError)): annotation(row | {'lead_instruments': '__import__("os").system("false")'})


class Integration(unittest.TestCase):
    def fixture(self, root, count=2):
        c = config()
        c['output'], c['cache'] = str(root / 'output'), str(root / 'cache')
        c['statistics']['bootstrap_repeats'] = 10
        c['statistics']['fad_sensitivity_counts'] = []
        c['dataset_audit'] = str(root / 'audit.json'); atomic(root / 'audit.json', {'mock': True})
        references, generated = [], []
        for i in range(count):
            a = (np.sin(np.arange(20000) * .1 * (i + 1)) * .2).astype(np.float32)
            path = root / (str(i) + '.wav'); sf.write(path, a, 1000, subtype='FLOAT')
            base = {'image_id': str(i), 'annotation_group_id': 'group0', 'dataset': 'artificial', 'split': 'mock',
                    'reference_audio_sha': digest(path), 'path': str(path), 'audio_sha': digest(path),
                    'annotation': {'genre': 'Ambient', 'emotion': 'Sad, depressing', 'valence': float(i % 3 + 3), 'arousal': float(i % 3 + 5),
                                   'lead_instruments': ['Piano'], 'supporting_instruments': ['Theremin'],
                                   'music_tags': 'ambient, piano', 'music_caption': 'An ambient piano piece.'}}
            references.append(base | {'sample_id': str(i) + '_reference', 'method': 'Reference', 'generation_seed': None})
            generated += [base | {'sample_id': str(i) + '_' + m, 'method': m, 'generation_seed': 0} for m in METHODS]
        manifest = {'references': references, 'generated': generated, 'methods': list(METHODS)}
        run = root / 'run'; run.mkdir()
        atomic(run / 'plan.json', {'contract': contract(c, {'mock': True}, {}), 'input': manifest, 'mode': 'pilot', 'real_evaluation': False})
        return c, run

    def mock_factory(self, name, spec, device):
        def predict(wave, texts):
            x = float(np.sqrt(np.mean(wave ** 2)))
            if name == 'vggish': return {'fad_vggish_features': np.array([[x, .1], [.2, x], [.3, .4]])}
            if name == 'essentia_tags': return {k + '_scores': np.full(len(read(spec['metadata'][k])['classes']), .6) for k in ('genre', 'instrument', 'mood')}
            if name == 'essentia_va': return {'va': np.array([4., 6.])}
            if name == 'clap_music':
                self.assertEqual(set(texts), {'music_tags', 'music_caption'})
                return {'fad_clap_features': np.array([[1., x], [x, 1.]]), 'clap_audio_embedding': np.array([1., x]),
                        'clap_text_music_tags': np.array([1., .3]), 'clap_text_music_caption': np.array([1., .5])}
            return {'passt_segment_probs': np.full((2, 527), 1 / 527)}
        return predict

    def test_mock_end_to_end_and_immutable_reaggregate(self):
        with tempfile.TemporaryDirectory() as td:
            c, run = self.fixture(Path(td))
            original = {p: digest(p) for p in Path(td).glob('*.wav')}
            for name in c['models']: worker(run, name, factory=self.mock_factory)
            first = aggregate(run)
            result = read(first / 'metrics.json')
            self.assertEqual(len(result['per_sample']), 16)
            self.assertEqual(set(result['fad']['vggish']['methods']), set(METHODS))
            self.assertEqual(len(list((first / 'figures').glob('*.svg'))), 12)
            self.assertIn('Reference', result['classification'])
            self.assertEqual(result['statistics']['target_va_distance']['methods']['D1']['annotation_groups'], 1)
            old = {p: digest(p) for p in run.rglob('*') if p.is_file()}
            second = aggregate(run)
            self.assertNotEqual(first, second)
            for p, sha in old.items(): self.assertEqual(digest(p), sha)
            for p, sha in original.items(): self.assertEqual(digest(p), sha)

    def test_partial_features_cannot_report_success(self):
        with tempfile.TemporaryDirectory() as td:
            c, run = self.fixture(Path(td))
            worker(run, 'vggish', factory=self.mock_factory)
            f = run / 'features/vggish.json'; value = read(f); value['records'].pop(); atomic(f, value)
            with self.assertRaises(ValueError): aggregate(run)

    def test_seven_method_80_audio_mock_features_and_tiers(self):
        with tempfile.TemporaryDirectory() as td:
            c, run = self.fixture(Path(td), count=10)
            for name in c['models']: worker(run, name, factory=self.mock_factory)
            result = read(aggregate(run) / 'metrics.json')
            self.assertEqual(result['counts']['valid'], 80)
            self.assertEqual(result['metric_tiers']['primary'][0], 'fad_vggish')
            inst = result['tag_evaluation']['D1']['instrument_strict']
            self.assertEqual(inst['eligible_images'], 10)
            self.assertIn('supporting', inst['roles'])
            self.assertEqual(inst['roles']['supporting']['eligible_images'], 0)
            self.assertIsNone(inst['roles']['supporting']['positive_score'])

    def test_unsupported_tags_excluded_and_anyhit_distinct_from_recall(self):
        from evaluation.h1.metrics.tags import sample, aggregate as tags
        c = config()
        a = {'genre': 'NuJazz', 'lead_instruments': ['Piano'], 'supporting_instruments': ['Violin, fiddle']}
        f = {k + '_scores': np.zeros(len(t['native_classes'])) for k, t in c['tag_taxonomies'].items()}
        f['instrument_scores'][c['tag_taxonomies']['instrument']['native_classes'].index('piano')] = 1.
        # Force the other annotated instrument below the top five.
        for i in range(8): f['instrument_scores'][i] = .8
        f['instrument_scores'][c['tag_taxonomies']['instrument']['native_classes'].index('violin')] = .01
        s, d = sample({'annotation': a}, f, f, c)
        self.assertIsNone(s['genre_strict_positive_score'])
        self.assertEqual(s['instrument_strict_any_hit@5'], 1.)
        self.assertEqual(s['instrument_strict_recall@5'], .5)
        r = tags([{'method': 'D1', 'genre': a['genre'], 'annotation_group_id': 'g', 'tag_details': d}], c)
        self.assertEqual(r['D1']['genre_strict']['eligible_images'], 0)
        self.assertIsNone(r['D1']['genre_strict']['micro']['recall@5'])

    def test_taxonomy_native_order_rejected(self):
        from evaluation.h1.metrics.tags import validate
        c = config()
        with tempfile.TemporaryDirectory() as td:
            t = copy.deepcopy(c['tag_taxonomies']['genre']); t['native_classes'].reverse()
            p = Path(td) / 'wrong.json'; atomic(p, t)
            c['tag_taxonomy_files']['genre'] = str(p)
            with self.assertRaisesRegex(ValueError, 'order'): validate(c)

    def test_changed_source_is_rejected_even_with_cached_features(self):
        with tempfile.TemporaryDirectory() as td:
            c, run = self.fixture(Path(td))
            worker(run, 'vggish', factory=self.mock_factory)
            Path(td, '0.wav').write_bytes(b'changed original')
            with self.assertRaises(ValueError): worker(run, 'vggish', factory=self.mock_factory)

    def test_missing_models_and_unfrozen_main_never_infer(self):
        c = config()
        with patch('evaluation.h1.metrics.pipeline.preflight', return_value={'missing_assets_or_dependencies': ['checkpoint']}), \
             patch('evaluation.h1.metrics.adapters.create', side_effect=AssertionError('No inference')):
            with self.assertRaises(ValueError): evaluate(c, 'main')
        with tempfile.TemporaryDirectory() as td:
            c['output'] = td
            with patch('evaluation.h1.metrics.pipeline.preflight', return_value={'missing_assets_or_dependencies': [], 'contract': {}}):
                with self.assertRaises(FileNotFoundError): evaluate(c, 'main')

    def test_freeze_requires_review(self):
        c = config()
        with patch('evaluation.h1.metrics.pipeline.preflight', return_value={'missing_assets_or_dependencies': [], 'contract': {}}):
            with self.assertRaises(ValueError): freeze(c)


if __name__ == '__main__': unittest.main()
