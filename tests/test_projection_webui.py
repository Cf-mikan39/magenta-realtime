"""Normal WebUI integration with real streaming/control paths, fake models."""
import asyncio
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from magenta_rt.audio import Waveform
from magenta_rt.realtime_server import PromptDefinition
from magenta_rt.style_encoding import StyleEncoder
from magenta_rt.visual_conditioning import VisualConditioning
from magenta_rt.webui.app import create_app
from magenta_rt.webui.backends import BackendManager, validate_direct_image
from magenta_rt.webui.config import DEFAULT, DIRECT, load
from magenta_rt.webui.recording import AsyncRecorder
from magenta_rt.webui.session import VisualSession


def unit(index):
    value = np.zeros(768, np.float32)
    value[index] = 1
    return value


class FakeMrt:
    def __init__(self):
        self.styles, self.states, self.maps = [], [], []
        self._style_model = self

    def embed_style(self, text, **kwargs):
        return unit(0)

    def map_text_embeddings(self, value, **kwargs):
        self.maps.append((value.copy(), kwargs, threading.current_thread().name))
        return unit(2)

    def generate(self, *, style, state, **kwargs):
        self.styles.append(None if style is None else style.copy())
        self.states.append(state)
        return Waveform(np.zeros((1920, 2), np.float32), sample_rate=48000), (state or 0)+1


def receive(ws, kind):
    for _ in range(200):
        message = ws.receive()
        if message.get('text'):
            data = json.loads(message['text'])
            if data['type'] == 'error':
                raise AssertionError(data)
            if data['type'] == kind:
                return data
    raise AssertionError('Missing message ' + kind)


def image():
    result = BytesIO()
    Image.new('RGB', (16, 16)).save(result, 'PNG')
    return result.getvalue()


class WebIntegration(unittest.TestCase):
    def test_four_methods_blend_mapper_restore_and_recurrent_state(self):
        for model in DIRECT:
            with self.subTest(model=model):
                mrt = FakeMrt()
                app = create_app(mrt=mrt, model_name='fake', buffer_frames=3, prime_frames=3)
                calls = []

                async def infer(manager, selected, data, host, timeout):
                    calls.append(selected)
                    return unit(1)

                visual = dict(enabled=True, mode='still', model=model, generation=1, ratio='0:1')
                prompts = [dict(id=0, text='normal', weight=0)]
                with patch.object(BackendManager, 'infer', infer), TestClient(app) as client:
                    html = client.get('/').text
                    for key in DIRECT:
                        self.assertIn(f'value="{key}"', html)
                    self.assertIn('value="gemma" selected', html)
                    self.assertEqual(client.get('/static/app.js').status_code, 200)
                    self.assertEqual(client.get('/static/visual-input.js').status_code, 200)
                    self.assertEqual(client.get('/static/audio-worklet.js?v=11').status_code, 200)
                    with client.websocket_connect('/ws/audio') as ws:
                        hello = receive(ws, 'hello')
                        self.assertEqual(len(hello['visual_models']), 7)
                        ws.send_json(dict(type='start', prompts=prompts, visual=visual))
                        receive(ws, 'stream_started')
                        self.assertTrue(all(x is None for x in mrt.styles))
                        url = f"/api/visual/frame/{hello['visual_session']}?generation=1&sequence=1"
                        self.assertEqual(client.post(url, content=image()).status_code, 202)
                        applied = receive(ws, 'visual_applied')
                        self.assertEqual(applied['kind'], 'projection')
                        self.assertEqual(applied['tags'], [])
                        self.assertEqual(applied['effective_visual_share'], 1)
                        receive(ws, 'metrics')
                        np.testing.assert_array_equal(mrt.styles[-1], unit(2 if model in ('D3', 'D4') else 1))
                        ws.send_json(dict(type='set_weights', weights=[dict(id=0, weight=1)]))
                        ws.send_json(dict(type='visual_config', **{**visual, 'ratio': '2:1'}))
                        self.assertAlmostEqual(receive(ws, 'visual_state')['effective_visual_share'], 1/3)
                        receive(ws, 'metrics')
                        expected = (unit(0)*2 + unit(2 if model in ('D3', 'D4') else 1))/3
                        np.testing.assert_allclose(mrt.styles[-1], expected)
                        self.assertEqual(mrt.states[0], None)
                        self.assertEqual(mrt.states[1:], list(range(1, len(mrt.states))))
                        ws.send_json(dict(type='stop'))
                    self.assertEqual(len(mrt.maps), 1 if model in ('D3', 'D4') else 0)
                    if mrt.maps:
                        self.assertEqual(mrt.maps[0][1], dict(seed=0, normalize=True))
                        self.assertTrue(mrt.maps[0][2].startswith('mrt-style'))
                    with client.websocket_connect('/ws/audio') as ws:
                        receive(ws, 'hello')
                        ws.send_json(dict(type='start', prompts=prompts, visual=visual,
                                          visual_tags={'restore_key': applied['restore_key']}))
                        cached = receive(ws, 'visual_applied')
                        self.assertEqual(cached['effective_visual_share'], 1)
                        receive(ws, 'stream_started')
                        self.assertEqual(calls, [model])
                        ws.send_json(dict(type='stop'))

    def test_vlm_tags_still_use_musiccoca_and_error_keeps_stream_alive(self):
        mrt = FakeMrt()
        app = create_app(mrt=mrt, model_name='fake', buffer_frames=3, prime_frames=3)

        async def infer(*args):
            return 'calm, piano'

        with patch.object(BackendManager, 'infer', infer), TestClient(app) as client:
            with client.websocket_connect('/ws/audio') as ws:
                hello = receive(ws, 'hello')
                config = dict(enabled=True, mode='still', model='gemma', ratio='1:1', generation=1)
                ws.send_json(dict(type='start', prompts=[dict(id=0, text='ambient', weight=1)], visual=config))
                receive(ws, 'stream_started')
                url = f"/api/visual/frame/{hello['visual_session']}?generation=1&sequence=1"
                self.assertEqual(client.post(url, content=image()).status_code, 202)
                self.assertEqual(receive(ws, 'visual_applied')['tags'], ['calm', 'piano'])
                ws.send_json(dict(type='visual_config', **{**config, 'generation': 2, 'model': 'bad'}))
                receive(ws, 'visual_error')
                receive(ws, 'metrics')
                ws.send_json(dict(type='stop'))


class AsyncChecks(unittest.IsolatedAsyncioTestCase):
    async def test_stale_frame_is_not_applied_and_pending_queue_keeps_latest(self):
        manager = BackendManager(load(), DEFAULT)
        mrt = FakeMrt()
        encoder = StyleEncoder(mrt)
        condition = VisualConditioning([PromptDefinition(0, 'normal', 1)], [unit(0)])
        sent, calls = [], []
        blocked = asyncio.Event()
        entered = asyncio.Event()

        async def send(value):
            sent.append(value)

        async def infer(model, data, host, timeout):
            calls.append(data)
            entered.set()
            await blocked.wait()
            return unit(1)

        manager.infer = infer
        session = VisualSession(condition, encoder, send, host='unused',
                                inference_lock=asyncio.Lock(), manager=manager)
        try:
            settings = dict(enabled=True, mode='screen', model='D1', generation=1)
            await session.configure(settings)
            session.submit(b'a', 1, 1)
            await entered.wait()
            session.submit(b'b', 1, 2)
            session.submit(b'c', 1, 3)
            await session.configure({**settings, 'generation': 2, 'model': 'D3'})
            session.submit(b'd', 2, 1)
            blocked.set()
            for _ in range(100):
                if any(v['type'] == 'visual_applied' for v in sent):
                    break
                await asyncio.sleep(.01)
            self.assertEqual(calls, [b'a', b'd'])
            self.assertEqual([v['generation'] for v in sent if v['type'] == 'visual_applied'], [2])
        finally:
            await session.close()
            encoder.close()
            await manager.close()

    async def test_vlm_sdk_and_cleanup_run_on_dedicated_thread(self):
        manager = BackendManager(load(), DEFAULT)
        threads = []

        class Backend:
            provider = 'gemini'
            def __init__(self, *args, **kwargs):
                threads.append(threading.current_thread().name)
            async def infer(self, jpeg):
                threads.append(threading.current_thread().name)
                return 'calm, piano'
            async def close(self):
                threads.append(threading.current_thread().name)

        with patch('magenta_rt.webui.backends.VlmBackend', Backend):
            self.assertEqual(await manager.infer('gemini', image(), 'unused', 1), 'calm, piano')
            await manager.close()
        self.assertEqual(len(threads), 3)
        self.assertTrue(all(t.startswith('webui-vlm') for t in threads))

    async def test_recording_is_exact_and_disk_does_not_block_audio_loop(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = AsyncRecorder(folder)
            await recorder.astart()
            original = recorder.writer.write
            def slow(samples):
                time.sleep(.06)
                original(samples)
            recorder.writer.write = slow
            task = asyncio.create_task(recorder.awrite(np.ones((1920, 2), np.float32)*.25))
            await asyncio.sleep(.01)
            self.assertFalse(task.done())
            self.assertTrue(recorder.snapshot().active)
            await task
            result = await recorder.astop()
            import wave
            with wave.open(result.path) as audio:
                self.assertEqual(audio.getnframes(), 1920)
                expected = np.full((1920, 2), 8192, '<i2').tobytes()
                self.assertEqual(audio.readframes(1920), expected)
            await recorder.aclose()

    async def test_restore_token_is_model_bound_and_input_is_original_bytes(self):
        manager = BackendManager(load(), DEFAULT)
        try:
            token = manager.remember('D1', unit(1))
            self.assertIsNone(manager.restore('D2', token))
            np.testing.assert_array_equal(manager.restore('D1', token), unit(1))
            self.assertEqual(validate_direct_image(image()), image())
        finally:
            await manager.close()

    async def test_visual_cleanup_error_does_not_skip_producer_cleanup(self):
        manager = BackendManager(load(), DEFAULT)
        encoder = StyleEncoder(FakeMrt())
        condition = VisualConditioning([PromptDefinition(0, 'normal', 1)], [unit(0)])
        async def send(message):
            pass
        async def failed_release(host):
            raise ConnectionError('Ollama stopped')
        session = VisualSession(condition, encoder, send, host='unused',
                                inference_lock=asyncio.Lock(), manager=manager)
        with patch.object(manager, 'release', failed_release):
            await session.close()
        self.assertTrue(session.task.done())
        encoder.close()
        await manager.close()


if __name__ == '__main__':
    unittest.main()
