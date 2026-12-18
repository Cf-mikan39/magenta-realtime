"""Local VLM first-five tests; fake transport/images/inference only."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from evaluation.h1.common import atomic, read, digest, identity
from evaluation.h1.conditions import cache_value, request_identity
from evaluation.h1.performance import local_vlm
from evaluation.h1.performance.tag_policy import verify_amendments

RAW = 'calm, piano, slow, ambient, warm, dark'


class Client:
    def __init__(self, *, wrong_digest=False, unload_failure=False):
        self.posts = []; self.wrong_digest = wrong_digest; self.unload_failure = unload_failure

    def get(self, url):
        if url.endswith('/api/tags'):
            data = {'models': [{'name': n, 'digest': 'wrong' if self.wrong_digest else 'sha256:fake'}
                               for n in ('fake-gemma', 'fake-qwen')]}
        else:
            data = {'version': 'fake-version'}
        return httpx.Response(200, json=data, request=httpx.Request('GET', url))

    def post(self, url, **kwargs):
        self.posts.append(kwargs['json'])
        return httpx.Response(503 if self.unload_failure else 200, json={}, request=httpx.Request('POST', url))


class LocalVLM(unittest.TestCase):
    def fixture(self, root):
        config = read(local_vlm.DEFAULT); config['archive_root'] = str(root/'outputs/evaluation/archives')
        policy = root/'policy.json'; atomic(policy, config)
        generation = root/'generation'; generation.mkdir()
        image = root/'fake-image'; image.write_bytes(b'synthetic bytes; decoder mocked')
        rows = [{'id': 'sample', 'image_path': str(image), 'image_sha256': digest(image)}]
        settings = {'prompt': 'synthetic prompt', 'allow_extra_tags': False, 'timeout_seconds': 10,
                    'ollama_host': 'http://127.0.0.1:1'}
        models = {m: {'key': m, 'provider': 'ollama', 'model': n, 'manifest_sha256': 'fake'}
                  for m, n in (('V2', 'fake-gemma'), ('V3', 'fake-qwen'))}
        reg = {'signature': 'MOCK', 'config': {'output': str(generation), 'cache': str(root/'cache'), 'vlm': settings},
               'models': {'methods': models, 'ollama_root': str(root/'ollama')}, 'preprocess': {}, 'dataset': {'sets': {'main': rows}}}
        return reg, policy, config

    def cache(self, reg, method, raw=RAW):
        row = reg['dataset']['sets']['main'][0]; settings = reg['config']['vlm']; model = reg['models']['methods'][method]
        key = request_identity(model, row['image_sha256'], identity(settings['prompt']), settings, {})
        folder = Path(reg['config']['cache'])/'vlm_text'
        cache_value(folder, key, lambda: {'raw': raw, 'response': {'raw': raw, 'usage': {'total_duration': 123}},
                                        'attempts': [{'status': 'complete', 'seconds': 2.}], 'model': model['model']})
        return folder/(key+'.json')

    def patches(self, root):
        stack = ExitStack()
        stack.enter_context(patch.object(local_vlm, 'ROOT', root))
        stack.enter_context(patch.object(local_vlm, 'ollama_server_digests', return_value=['fake']))
        stack.enter_context(patch('magenta_rt.vlm.prepare_image', return_value=b'fake jpeg'))
        return stack

    def test_cached_gemma_and_new_qwen_both_adopt_first_five_and_archive(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); reg, policy, config = self.fixture(root); old = self.cache(reg, 'V2'); original_bytes = old.read_bytes()
            calls = []
            async def infer(model, jpeg, settings, path):
                calls.append((model['model'], jpeg, settings))
                value = {'raw': RAW, 'response': {'raw': RAW, 'usage': {}}, 'attempts': [{'status': 'complete', 'seconds': 3.}]}
                atomic(path, {'response': value['response'], 'attempts': value['attempts']}); return value
            client = Client()
            with self.patches(root):
                local_vlm.prefetch(reg, root/'collector', policy, infer=infer, client=client)
                self.assertEqual(len(verify_amendments(reg)), 2)
            self.assertEqual([x[0] for x in calls], ['fake-qwen'])
            self.assertEqual(calls[0][1], b'fake jpeg'); self.assertEqual(calls[0][2], reg['config']['vlm'])
            self.assertEqual(read(old)['raw'], 'calm, piano, slow, ambient, warm')
            self.assertEqual(read(old)['response']['raw'], RAW)
            s = read(root/'collector/summary.json'); self.assertEqual(s['status'], 'complete')
            self.assertEqual(s['methods']['V2']['cache_reused'], 1)
            self.assertEqual(s['methods']['V2']['api_response_seconds'], 0)
            self.assertEqual(s['methods']['V3']['api_response_seconds'], 3)
            archive = next((Path(config['archive_root'])/'V2').glob('*/original.json'))
            self.assertEqual(archive.read_bytes(), original_bytes)
            self.assertEqual(client.posts, [{'model': 'fake-gemma', 'keep_alive': 0}, {'model': 'fake-qwen', 'keep_alive': 0}])

    def test_valid_cache_is_byte_identical_and_never_reinferred(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); reg, policy, _ = self.fixture(root)
            paths = [self.cache(reg, m, 'calm, piano, slow') for m in ('V2', 'V3')]
            before = [p.read_bytes() for p in paths]
            async def no_infer(*args): raise AssertionError('No model inference for valid caches')
            with self.patches(root):
                local_vlm.prefetch(reg, root/'collector', policy, infer=no_infer, client=Client())
            self.assertEqual([p.read_bytes() for p in paths], before)
            self.assertEqual(read(root/'collector/summary.json')['methods']['V3']['fresh_requests'], 0)

    def test_offline_preparation_repairs_cached_overlength_without_api(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); reg, policy, _ = self.fixture(root); cache = self.cache(reg, 'V2')
            with self.patches(root), patch.object(local_vlm, 'infer_vlm', side_effect=AssertionError('No API')):
                a = local_vlm.prepare_cached(reg, policy); b = local_vlm.prepare_cached(reg, policy)
            self.assertEqual(a['methods']['V2'], {'cached_inputs': 1, 'first5_records': 1})
            self.assertEqual(a, b); self.assertEqual(len(read(cache)['raw'].split(',')), 5)

    def test_other_format_errors_still_stop_and_leave_original_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); reg, policy, _ = self.fixture(root); cache = self.cache(reg, 'V2', 'calm,\npiano, slow')
            before = cache.read_bytes()
            with self.patches(root), self.assertRaises(ValueError):
                local_vlm.prepare_cached(reg, policy)
            self.assertEqual(cache.read_bytes(), before)

    def test_model_identity_mismatch_does_not_infer_or_unload(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); reg, policy, _ = self.fixture(root); client = Client(wrong_digest=True)
            async def no_infer(*args): raise AssertionError('No request to an unverified server')
            with self.patches(root), self.assertRaisesRegex(ValueError, 'identity mismatch'):
                local_vlm.prefetch(reg, root/'collector', policy, infer=no_infer, client=client)
            self.assertEqual(client.posts, [])
            self.assertEqual(read(root/'collector/summary.json')['status'], 'incomplete')

    def test_unload_failure_never_marks_collection_complete(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); reg, policy, _ = self.fixture(root)
            self.cache(reg, 'V2', 'calm, piano, slow'); client = Client(unload_failure=True)
            with self.patches(root), self.assertRaises(httpx.HTTPStatusError):
                local_vlm.prefetch(reg, root/'collector', policy, client=client)
            self.assertEqual(read(root/'collector/summary.json')['status'], 'incomplete')

    def test_adopted_policy_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); reg, policy, config = self.fixture(root)
            with self.patches(root), patch.object(local_vlm, 'DEFAULT', policy):
                local_vlm.seal_policy(reg, policy); self.assertIsNotNone(local_vlm.verify_policy(reg))
                atomic(policy, {**config, 'id': 'changed'})
                with self.assertRaises(ValueError): local_vlm.verify_policy(reg)

    def test_policy_cannot_be_adopted_after_test_audio_exists(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); reg, policy, config = self.fixture(root)
            audio = Path(reg['config']['output'])/'main/audio'; audio.mkdir(parents=True)
            (audio/'sample.wav').write_bytes(b'synthetic')
            with self.patches(root), self.assertRaisesRegex(ValueError, 'before Test music'):
                local_vlm.prepare_cached(reg, policy)

    def test_launcher_prefills_both_routes_then_calls_original_main(self):
        from scripts.h1_throttled_main import main
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); reg, policy, config = self.fixture(root)
            (Path(reg['config']['output'])/'registration.json').write_text('{}')
            reg['config']['python'] = {'mrt2': '/synthetic/python'}
            reg['config']['vlm']['external_api_approved'] = True
            queue = {'schema': 'h1_gemini_queue_v1', 'enabled': True, 'request_interval_seconds': 120,
                     'max_backoff_seconds': 3600, 'max_retry_wait_seconds_per_image': 259200}
            order = []
            with self.patches(root), patch.dict('os.environ', {'GEMINI_API_KEY': 'synthetic-key'}), \
                 patch('evaluation.h1.pipeline.config_parts', return_value=reg['config']), \
                 patch('evaluation.h1.pipeline.registration', return_value=reg), \
                 patch('evaluation.h1.common.read', side_effect=lambda p:queue if Path(p).name=='queue.json' else config), \
                 patch('evaluation.h1.performance.gemini_queue.prefetch', side_effect=lambda *a:order.append('gemini')), \
                 patch('evaluation.h1.performance.local_vlm.prefetch', side_effect=lambda *a:order.append('local')), \
                 patch('evaluation.h1.performance.tag_policy.verify_amendments', return_value=[]), \
                 patch('scripts.h1_throttled_main.subprocess.run', return_value=SimpleNamespace(returncode=0)) as run:
                code = main(['--execute', '--generation-config', 'mock', '--queue-config', 'queue.json',
                             '--queue-output', str(root/'observer/gemini_queue'), '--local-vlm-config', str(policy)])
            self.assertEqual(code, 0); self.assertEqual(order, ['gemini', 'local'])
            self.assertIn('--run-main', run.call_args.args[0])
            self.assertEqual(Path(run.call_args.args[0][2]).name, 'h1_multimodal_benchmark.py')


if __name__ == '__main__': unittest.main()
