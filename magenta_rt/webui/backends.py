"""Latest-frame inference resources; no blocking I/O on the audio event loop."""
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import contextlib
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import tempfile

import numpy as np

from magenta_rt.vlm import VlmBackend, MODELS, prepare_image
from .config import ROOT


async def drain(future):
    """Do not release model ownership while an offloaded operation still runs."""
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not future.cancelled():
            future.exception()
        raise


def validate_direct_image(data):
    from PIL import Image
    with Image.open(BytesIO(data)) as image:
        if image.format not in ('JPEG', 'PNG', 'WEBP', 'BMP'):
            raise ValueError('Use JPEG, PNG, WebP or BMP')
        if image.width * image.height > 24_000_000:
            raise ValueError('Image exceeds 24 megapixels')
        image.verify()
    # Keep original bytes: use exactly the trained encoder preprocessing.
    return data


class BackendManager:
    def __init__(self, config, config_path):
        self.config, self.config_path = config, Path(config_path).resolve()
        self.lock = asyncio.Lock()
        self.io = ThreadPoolExecutor(max_workers=1, thread_name_prefix='webui-vlm')
        self.io_loop = None
        self.backend = None
        self.process = None
        self.model = None
        self.log = None
        self.folder = None
        self.cache = OrderedDict()

    async def _io(self, fn, *args):
        future = asyncio.get_running_loop().run_in_executor(self.io, fn, *args)
        return await drain(future)

    def _vlm(self, model, host, timeout, jpeg):
        if self.io_loop is None:
            self.io_loop = asyncio.new_event_loop()
        async def work():
            if self.backend is None:
                self.backend = VlmBackend(model, host=host, timeout=timeout)
            return await asyncio.wait_for(self.backend.infer(jpeg), timeout)
        return self.io_loop.run_until_complete(work())

    def _close_vlm(self, host):
        if self.backend is None:
            return
        async def close():
            try:
                if self.backend.provider == 'ollama':
                    # Release the GPU before loading a Projection encoder.
                    response = await self.backend.client.post('/api/generate', json={
                        'model': self.backend.model, 'keep_alive': 0})
                    response.raise_for_status()
            finally:
                await self.backend.close()
        try:
            self.io_loop.run_until_complete(close())
        finally:
            self.backend = None

    async def _clear(self, host):
        if self.process is not None:
            process, self.process = self.process, None
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 15)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
        if self.log:
            self.log.close()
            self.log = None
        try:
            await self._io(self._close_vlm, host)
        finally:
            self.model = None

    async def release(self, host):
        async with self.lock:
            await self._clear(host)

    async def infer(self, model, data, host, timeout):
        async with self.lock:
            if self.model != model:
                await self._clear(host)
                self.model = model
            if model in MODELS:
                jpeg = await asyncio.to_thread(prepare_image, data)
                return await self._io(self._vlm, model, host, timeout, jpeg)
            await asyncio.to_thread(validate_direct_image, data)
            try:
                if self.process is None:
                    def prepare():
                        folder = ROOT / 'outputs/webui'
                        folder.mkdir(parents=True, exist_ok=True)
                        folder = Path(tempfile.mkdtemp(prefix=model + '_', dir=folder))
                        return folder, (folder / 'worker.log').open('a')
                    self.folder, self.log = await asyncio.to_thread(prepare)
                    # Resolving a venv's python symlink selects the base Python
                    # and loses its installed Torch/encoder packages.
                    python = os.path.abspath(ROOT / Path(
                        self.config['projection_python']).expanduser())
                    self.process = await asyncio.create_subprocess_exec(
                        python, '-B', '-m',
                        'magenta_rt.webui.direct_worker', str(self.config_path), model,
                        str(os.getpid()), cwd=ROOT, stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE, stderr=self.log)
                    line = await asyncio.wait_for(self.process.stdout.readline(),
                                                  self.config['load_timeout_seconds'])
                    if not line or not json.loads(line).get('ready'):
                        raise RuntimeError('Projection load failed. See outputs/webui/*/worker.log; check model paths and GPU usage.')
                path = self.folder / 'input.image'
                try:
                    await drain(asyncio.get_running_loop().run_in_executor(
                        None, path.write_bytes, data))
                    self.process.stdin.write((json.dumps({'path': str(path)}) + '\n').encode())
                    await self.process.stdin.drain()
                    line = await asyncio.wait_for(self.process.stdout.readline(),
                                                  self.config['inference_timeout_seconds'])
                    if not line:
                        raise RuntimeError('Projection worker stopped; see outputs/webui/*/worker.log')
                    result = json.loads(line)
                    if result.get('error'):
                        raise RuntimeError('Projection inference failed: ' + result['error'])
                    if result['space'] != self.config['methods'][model]['space']:
                        raise ValueError('Unexpected Projection embedding space')
                    return vector(result['value'])
                finally:
                    await drain(asyncio.get_running_loop().run_in_executor(
                        None, lambda: path.unlink(missing_ok=True)))
            except BaseException:
                # Never consume a delayed response as the next frame's result.
                await self._clear(host)
                raise

    def remember(self, model, value):
        token = secrets.token_urlsafe(24)
        self.cache[token] = (model, value.copy())
        while len(self.cache) > 8:
            self.cache.popitem(last=False)
        return token

    def restore(self, model, token):
        record = self.cache.get(token) if isinstance(token, str) else None
        if record is None or record[0] != model:
            return None
        self.cache.move_to_end(token)
        return record[1].copy()

    async def close(self):
        try:
            await self.release('')
        finally:
            if self.io_loop is not None:
                await self._io(self.io_loop.close)
            self.io.shutdown(wait=False, cancel_futures=True)


def vector(value):
    value = np.asarray(value, np.float32)
    if value.shape != (768,) or not np.isfinite(value).all() or np.linalg.norm(value) < 1e-12:
        raise ValueError('Expected finite nonzero float32[768] style')
    return value
