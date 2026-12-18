"""Synthetic sealed common7 manifests. No real inference/API or Test media."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from evaluation.h1.common import atomic, read, digest, identity, METHODS
from evaluation.h1.metrics.inputs import source_manifest
from evaluation.h1.metrics.pipeline import config


class CommonInput(unittest.TestCase):
    @contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td); root = parent / 'pilot'; (root / 'audio').mkdir(parents=True)
            c = config(); c['pilot_seven_run'] = str(root); c['dataset_audit'] = str(parent / 'audit.json')
            selected = [{'id': str(i), 'group_id': str(i // 2), 'split': 'val', 'audio_sha256': 'ref-sha',
                         'audio_path': str(parent / 'reference.wav'), 'genre': 'Ambient', 'lead_instruments': ['Piano'],
                         'supporting_instruments': [], 'valence': 4, 'arousal': 6, 'emotion': 'Sad, depressing',
                         'music_tags': 'ambient, piano', 'music_caption': 'An ambient piano piece.'} for i in range(10)]
            atomic(parent / 'audit.json', {'sets': {'pilot': selected, 'main': []}})
            gc = {'models': {'methods': {m: {'sha256': 'mock-' + m} for m in METHODS}, 'mrt2_sha256': 'mock-mrt'},
                  'generation': {'temperature': 1.1, 'top_k': 50}, 'vlm': {'prompt': 'MOCK ONLY'}}
            reg = {'config': gc, 'models': gc['models'], 'dataset': {'sets': {'pilot': selected, 'main': []}}, 'sources': {}}
            reg['signature'] = identity(reg)
            atomic(parent / 'registration.json', reg); atomic(parent / 'pilot_images.json', selected)
            (parent / 'vlm_prompt.txt').write_text(gc['vlm']['prompt'])
            atomic(root / 'plan.json', {**reg, 'mode': 'pilot', 'selected': selected, 'methods': list(METHODS), 'frames': 500, 'seconds': 20})
            wav = root / 'audio/mock.wav'; sf.write(wav, np.zeros((960000, 2), np.float32), 48000, subtype='FLOAT')
            style = list(range(6)) + [-1] * 6
            positive = [t + 7 for t in style] + [6] * 129 + [20, 24, 12]
            actual = {'init_calls': 1, 'streaming_steps': 500, 'style_before_offset': style,
                      'mask_positions': list(range(6, 12)), 'mask_value': -1, 'offset': 7, 'masked_reserved_value': 6,
                      'cfg_tokens': [20, 24, 12], 'positive': positive,
                      'negative': {'musiccoca': [6] * 12 + positive[12:], 'notes': positive},
                      'constants': {'temperature': [1.1], 'top_k': [50], 'classifier_free_guidance_scale_musiccoca': [1.6],
                                    'classifier_free_guidance_scale_notes': [2.4]},
                      'initial_state': 'state=None; original _jit_init_state called exactly once'}
            for row in selected:
                for m in METHODS:
                    atomic(root / 'audio' / (row['id'] + '_' + m + '_seed0.json'),
                           {'status': 'complete', 'registration': reg['signature'], 'image_id': row['id'], 'method': m,
                            'generation_seed': 0, 'parameter_seed': 42, 'generation': gc['generation'],
                            'checkpoint': gc['models']['methods'][m], 'mrt2_checkpoint_sha256': gc['models']['mrt2_sha256'],
                            'gain': 1., 'original': True, 'rvq12': list(range(12)), 'actual_conditioning': actual,
                            'wav': 'audio/mock.wav', 'wav_sha256': digest(wav)})
            self.seal(root, reg['signature'])
            with patch('evaluation.h1.pipeline.config_parts', return_value=gc):
                yield c, root, reg

    def seal(self, root, signature):
        atomic(root / 'summary.json', {'status': 'complete', 'registration': signature, 'mode': 'pilot', 'clip_count': 70,
               'files': {str(p.relative_to(root)): digest(p) for p in root.rglob('*') if p.is_file() and p.name != 'summary.json'}})

    def test_full_80_registered_input(self):
        with self.fixture() as (c, root, reg):
            result = source_manifest(c, 'pilot_seven', True)
            self.assertEqual((len(result['references']), len(result['generated'])), (10, 70))
            self.assertEqual(set(result['methods']), set(METHODS))
            self.assertIn('generation_config_sha', result['generated'][0])
            self.assertIn('music_caption', result['generated'][0]['annotation'])

    def test_missing_completion_pending_without_zeros(self):
        with self.fixture() as (c, root, reg):
            (root / 'summary.json').unlink()
            result = source_manifest(c, 'pilot_seven')
            self.assertEqual(result['status'], 'pending_input')
            self.assertNotIn('generated', result)

    def test_missing_method_and_mixed_registration_rejected(self):
        for mutation in ('missing', 'registration', 'seed', 'state', 'checkpoint', 'wave_sha'):
            with self.subTest(mutation=mutation), self.fixture() as (c, root, reg):
                p = root / 'audio/0_V1_seed0.json'
                if mutation == 'missing': p.unlink()
                else:
                    value = read(p)
                    if mutation == 'registration': value['registration'] = 'other-run'
                    if mutation == 'seed': value['generation_seed'] = 1
                    if mutation == 'state': value['actual_conditioning']['init_calls'] = 0
                    if mutation == 'checkpoint': value['checkpoint'] = {'sha256': 'wrong'}
                    if mutation == 'wave_sha': value['wav_sha256'] = 'wrong'
                    atomic(p, value)
                self.seal(root, reg['signature'])
                with self.assertRaises((ValueError, FileNotFoundError)):
                    source_manifest(c, 'pilot_seven')

    def test_sealed_plan_and_config_changes_rejected(self):
        for mutation in ('unsealed_plan', 'mode', 'config', 'split', 'registration_fingerprint', 'missing_seal'):
            with self.subTest(mutation=mutation), self.fixture() as (c, root, reg):
                if mutation == 'registration_fingerprint':
                    value = read(root.parent / 'registration.json'); value['signature'] = 'wrong'
                    atomic(root.parent / 'registration.json', value)
                elif mutation == 'config':
                    value = read(root.parent / 'registration.json'); value['config']['generation']['temperature'] = 2
                    value['signature'] = identity({k: v for k, v in value.items() if k != 'signature'})
                    atomic(root.parent / 'registration.json', value)
                elif mutation == 'missing_seal':
                    value = read(root / 'summary.json'); value['files'].pop('audio/0_V1_seed0.json'); atomic(root / 'summary.json', value)
                else:
                    value = read(root / 'plan.json')
                    if mutation == 'split': value['selected'][0]['split'] = 'test'
                    else: value['mode'] = 'main'
                    atomic(root / 'plan.json', value)
                    if mutation != 'unsealed_plan': self.seal(root, reg['signature'])
                with self.assertRaises(ValueError): source_manifest(c, 'pilot_seven')


if __name__ == '__main__': unittest.main()
