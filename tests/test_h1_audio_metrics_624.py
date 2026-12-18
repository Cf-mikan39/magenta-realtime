"""Artificial cohorts only; no Test audio inference or score inspection."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.h1.common import atomic, digest, identity, read, METHODS

spec = importlib.util.spec_from_file_location('h1_624', Path(__file__).resolve().parents[1] / 'scripts/h1_audio_metrics_624.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def cohort(count):
    ids = [module.EXCLUDED] + ['image' + str(i) for i in range(count - 1)]
    return {'methods': list(METHODS),
            'references': [{'image_id': i, 'method': 'Reference'} for i in ids],
            'generated': [{'image_id': i, 'method': m} for i in ids for m in METHODS]}


class CohortAmendment(unittest.TestCase):
    def test_symmetric_exclusion_preserves_order_fields_and_parent(self):
        original = cohort(3)
        for i, row in enumerate(original['generated']):
            row['arbitrary_provenance'] = {'seed': 0, 'index': i}
        before = copy.deepcopy(original)
        result = module.filter_input(original, module.EXCLUDED, 3)
        self.assertEqual(original, before)
        self.assertEqual(len(result['references']), 2)
        self.assertEqual(len(result['generated']), 14)
        self.assertEqual(result['generated'], [r for r in before['generated'] if r['image_id'] != module.EXCLUDED])

    def test_missing_duplicate_unknown_method_and_wrong_id_fail(self):
        valid = cohort(3)
        mutations = []
        missing = copy.deepcopy(valid); missing['generated'].pop(); mutations.append(missing)
        duplicate = copy.deepcopy(valid); duplicate['generated'][-1] = duplicate['generated'][6]; mutations.append(duplicate)
        unknown = copy.deepcopy(valid); unknown['generated'].append({'image_id': 'image0', 'method': 'other'}); mutations.append(unknown)
        repeated = copy.deepcopy(valid); repeated['references'][1] = repeated['references'][0]; mutations.append(repeated)
        for bad in mutations:
            with self.assertRaises(ValueError): module.filter_input(bad, module.EXCLUDED, 3)
        with self.assertRaises(ValueError): module.filter_input(valid, 'not-approved', 3)

    def fixture(self, root):
        base, run, audit = root / 'base', root / 'amended/main', root / 'audit.json'
        frozen = {'config': {'unchanged': True}}
        frozen['sha256'] = identity(frozen)
        parent = {'mode': 'main', 'contract': frozen, 'real_evaluation': True, 'input': cohort(625)}
        atomic(base / 'freeze.json', frozen); atomic(base / 'main/plan.json', parent)
        atomic(audit, {'freeze_sha256': digest(base / 'freeze.json'), 'short': [{'image_id': module.EXCLUDED}]})
        pins = [base / 'freeze.json', base / 'main/plan.json', audit]
        amendment = {'excluded_image_id': module.EXCLUDED, 'pins': {str(p): digest(p) for p in pins}}
        amendment['sha256'] = identity(amendment)
        plan = dict(parent, input=module.filter_input(parent['input'], module.EXCLUDED, 625),
                    input_amendment={'path': str(run / 'amendment.json'), 'sha256': amendment['sha256']})
        atomic(run / 'amendment.json', amendment); atomic(run / 'plan.json', plan)
        return base, run, pins

    def test_seal_validates_cohort_and_rejects_tampered_plan(self):
        with tempfile.TemporaryDirectory() as td:
            base, run, pins = self.fixture(Path(td))
            with patch.object(module, 'BASE', base), patch.object(module, 'RUN', run), patch.object(module, 'pinned_files', return_value=pins):
                self.assertEqual(len(module.verify()['input']['generated']), 4368)
                bad = read(run / 'plan.json'); bad['input']['generated'].pop(); atomic(run / 'plan.json', bad)
                with self.assertRaises(ValueError): module.verify()

    def test_parent_change_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            base, run, pins = self.fixture(Path(td))
            with patch.object(module, 'BASE', base), patch.object(module, 'RUN', run), patch.object(module, 'pinned_files', return_value=pins):
                frozen = read(base / 'freeze.json'); frozen['changed'] = True; atomic(base / 'freeze.json', frozen)
                with self.assertRaises(ValueError): module.verify()

    def test_full_original_validation_failure_never_starts_worker(self):
        from evaluation.h1.metrics import pipeline
        with tempfile.TemporaryDirectory() as td:
            base, run, pins = self.fixture(Path(td))
            with patch.object(module, 'BASE', base), patch.object(module, 'RUN', run), patch.object(module, 'pinned_files', return_value=pins), \
                 patch.object(pipeline, 'verify_contract', side_effect=ValueError('Frozen source changed')), \
                 patch.object(module.subprocess, 'run') as launch:
                with self.assertRaisesRegex(ValueError, 'Frozen source changed'): module.evaluate()
                launch.assert_not_called()

    def test_existing_workers_and_aggregation_use_filtered_cohort_without_legacy_report(self):
        from evaluation.h1.metrics.pipeline import worker
        from evaluation.h1.metrics.reports import aggregate
        fixture_spec = importlib.util.spec_from_file_location('h1_mock_fixture', Path(__file__).with_name('test_h1_audio_metrics.py'))
        fixture_module = importlib.util.module_from_spec(fixture_spec)
        fixture_spec.loader.exec_module(fixture_module)
        fixture = fixture_module.Integration()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c, run = fixture.fixture(root, count=3)
            legacy_report = root / 'must_not_publish.md'
            c['reports']['pilot'] = str(legacy_report)
            plan = read(run / 'plan.json')
            plan['contract']['config'] = c
            plan['contract']['sha256'] = identity({k: v for k, v in plan['contract'].items() if k != 'sha256'})
            plan['input'] = module.filter_input(plan['input'], '0', 3)
            plan['real_evaluation'] = True
            atomic(run / 'plan.json', plan)
            for name in c['models']:
                worker(run, name, factory=fixture.mock_factory)
            result = read(aggregate(run, aggregation_config=c) / 'metrics.json')
            self.assertEqual(result['counts']['references'], 2)
            self.assertEqual(result['counts']['generated'], 14)
            self.assertFalse(legacy_report.exists())


if __name__ == '__main__':
    unittest.main()
