"""Synthetic cache amendment only; no images, model inference, or API calls."""
import copy
from pathlib import Path
import tempfile
import unittest

from evaluation.h1.common import atomic, digest, identity, read, ROOT
from evaluation.h1.conditions import cache_value, request_identity
from evaluation.h1.performance.tag_policy import apply, first5, verify_amendments

POLICY = ROOT/'evaluation/h1/performance/configs/first5_tag_policy.json'


class FirstFive(unittest.TestCase):
    def test_first_fields_preserve_order_without_semantic_selection(self):
        self.assertEqual(first5(' loud , piano,, slow,  ambient , warm , dark'), 'loud, piano, slow, ambient, warm')

    def test_valid_output_is_unchanged_including_whitespace(self):
        text = '  warm , Piano, slow \n'
        self.assertEqual(first5(text), text)

    def test_select_before_deduplication_and_never_backfill(self):
        self.assertEqual(first5('piano, piano, slow, ambient, warm, dark'), 'piano, piano, slow, ambient, warm')

    def test_other_format_errors_are_not_repaired(self):
        for value in ('piano, slow\nambient, warm, dark, soft', '', 'x'*129+', a, b, c, d, e'):
            with self.subTest(value=value), self.assertRaises(ValueError): first5(value)


class Amendment(unittest.TestCase):
    def fixture(self, root):
        generation = root/'generation'; generation.mkdir()
        cache = root/'cache'; output = root/'amendment'
        settings = {'prompt': 'mock prompt', 'allow_extra_tags': False}
        model = {'model': 'synthetic', 'provider': 'gemini'}
        rows = [{'id': str(i), 'image_sha256': 'mock-image-'+str(i)} for i in range(2)]
        reg = {'signature': 'MOCK', 'config': {'output': str(generation), 'cache': str(cache), 'vlm': settings},
               'models': {'methods': {'V1': model}}, 'preprocess': {}, 'dataset': {'sets': {'main': rows}}}
        records, old = [], {}
        for row in rows:
            key = request_identity(model, row['image_sha256'], identity(settings['prompt']), settings, {})
            def produce():
                return {'raw': 'calm, piano, slow, ambient, warm, dark',
                        'response': {'raw': 'calm, piano, slow, ambient, warm, dark', 'usage': {'mock': 1}},
                        'attempts': [{'status': 'complete', 'seconds': 2.}]}
            cache_value(cache/'vlm_text', key, produce)
            p = cache/'vlm_text'/(key+'.json'); old[str(p)] = p.read_bytes()
            records.append({'image_id': row['id'], 'key': key, 'cache_path': str(p), 'cache_sha256': digest(p)})
        errors = root/'errors.json'; atomic(errors, {'registration': 'MOCK', 'count': 2, 'errors': records})
        return reg, errors, output, old

    def test_apply_archives_originals_and_keeps_provider_response_truthful(self):
        with tempfile.TemporaryDirectory() as td:
            reg, errors, output, old = self.fixture(Path(td))
            amendment = apply(reg, errors, POLICY, output)
            self.assertEqual(amendment[0]['changed_inputs'], 2)
            manifest = read(output/'manifest.json')
            for item in manifest['changes']:
                self.assertEqual(Path(item['original_archive']).read_bytes(), old[item['active_cache']])
                adopted = read(item['active_cache'])
                self.assertEqual(adopted['raw'], 'calm, piano, slow, ambient, warm')
                self.assertEqual(adopted['response']['raw'], 'calm, piano, slow, ambient, warm, dark')
                self.assertEqual(adopted['attempts'], [{'status': 'complete', 'seconds': 2.}])
                def must_not_infer(): raise AssertionError('No inference allowed')
                self.assertEqual(cache_value(Path(item['active_cache']).parent, item['key'], must_not_infer), adopted)
            self.assertEqual(verify_amendments(reg), amendment)

    def test_idempotence_and_resume_after_one_replacement(self):
        with tempfile.TemporaryDirectory() as td:
            reg, errors, output, old = self.fixture(Path(td))
            apply(reg, errors, POLICY, output)
            sealed = (output/'manifest.json').read_bytes()
            item = read(output/'manifest.json')['changes'][0]
            Path(item['active_cache']).write_bytes(old[item['active_cache']])
            apply(reg, errors, POLICY, output)
            self.assertEqual((output/'manifest.json').read_bytes(), sealed)
            verify_amendments(reg)

    def test_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            reg, errors, output, _ = self.fixture(Path(td))
            apply(reg, errors, POLICY, output)
            item = read(output/'manifest.json')['changes'][0]
            Path(item['active_cache']).write_bytes(b'corrupted')
            with self.assertRaises(ValueError): verify_amendments(reg)

    def test_original_identity_mismatch_changes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            reg, errors, output, old = self.fixture(Path(td))
            d = read(errors); d['errors'][0]['cache_sha256'] = 'wrong'; atomic(errors, d)
            with self.assertRaises(ValueError): apply(reg, errors, POLICY, output)
            self.assertFalse(output.exists())
            for path, data in old.items(): self.assertEqual(Path(path).read_bytes(), data)

    def test_do_not_amend_after_main_generation_starts(self):
        with tempfile.TemporaryDirectory() as td:
            reg, errors, output, _ = self.fixture(Path(td))
            (Path(reg['config']['output'])/'main').mkdir()
            with self.assertRaises(ValueError): apply(reg, errors, POLICY, output)


if __name__ == '__main__': unittest.main()
