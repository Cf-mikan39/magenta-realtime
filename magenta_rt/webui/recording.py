"""Move recording disk I/O off the audio event loop, without dropping frames."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from magenta_rt.realtime_server import WavRecorder
from .backends import drain


class AsyncRecorder:
    def __init__(self, *args, **kwargs):
        self.writer = WavRecorder(*args, **kwargs)
        self.current = self.writer.snapshot()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='webui-recording')

    def snapshot(self):
        return self.current

    async def _call(self, name, *args):
        def work():
            value = getattr(self.writer, name)(*args)
            self.current = self.writer.snapshot()
            return value
        return await drain(asyncio.get_running_loop().run_in_executor(self.executor, work))

    async def astart(self):
        return await self._call('start')

    async def astop(self):
        return await self._call('stop')

    async def awrite(self, samples):
        if self.current.active:
            await self._call('write', samples)

    async def aclose(self):
        try:
            await self.astop()
        finally:
            self.executor.shutdown(wait=False, cancel_futures=True)
