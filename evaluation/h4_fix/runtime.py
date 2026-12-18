"""Only H4 condition I/O changes; generator, queues and transforms reused."""
import asyncio
from pathlib import Path
import time
import numpy as np
from evaluation.h4.engine import Engine,STAGES
from evaluation.h4.common import absolute,manifest as original_manifest
from .gemini import GeminiIO


async def drain_on_cancel(task):
    try:return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:await asyncio.shield(task)
            except asyncio.CancelledError:continue
        # Retrieve an underlying error; cancellation still propagates.
        if not task.cancelled():task.exception()
        raise


class FixedEngine(Engine):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.direct_lock=asyncio.Lock();self.gemini_io=None
        if self.method=='V1':
            from .protocol import history
            spec=self.c['io_fix'];h=history(spec)
            if not self.allow_gemini or self.cap is None:raise ValueError('Gemini requires flag and cumulative cap')
            settings=dict(self.r['config']['vlm'],timeout_seconds=self.c['gemini']['timeout_seconds'],h4_interval_seconds=self.c['gemini']['min_interval_seconds'])
            self.gemini_io=GeminiIO(absolute(self.c['output'])/'gemini',h['count'],h['state_sha256'],self.cap,spec['gemini_retry'],self.m,settings,self.events)
            t=time.perf_counter()
            self.gemini_io.executor.submit(self.gemini_io.prepare).result()
            self.events.emit('gemini_io_prepared',elapsed_ms=(time.perf_counter()-t)*1000,client_lifecycle='unchanged frozen one-attempt adapter per physical request',api_requests=0)
    async def raw_direct(self,data,sequence):
        async def work():
            path=self.folder/('input_'+str(sequence)+'.png')
            await asyncio.to_thread(path.write_bytes,data)
            result=await asyncio.to_thread(self.direct.infer,path)
            stats=STAGES.get()
            if stats is not None:stats.update(result['stages'])
            z=np.asarray(result['value'],np.float32)
            if self.m['space']=='musiccoca_text_raw':z=await asyncio.to_thread(self.music.map_text_embeddings,z,seed=0,normalize=True)
            return z
        async with self.direct_lock:return await drain_on_cancel(asyncio.create_task(work()))
    async def vlm(self,jpeg):
        if self.method!='V1':return await super().vlm(jpeg)
        return await self.gemini_io.infer_async(jpeg)
    async def close(self):
        if self.gemini_io:await self.gemini_io.close()
        async with self.direct_lock:await super().close()


def fixed_manifest(config,folder,extra=None):
    from .protocol import source_pins
    # The original helper publishes an immutable artifact. Supply all sources
    # before that first publication, including them in its snapshots/signature.
    return original_manifest(config,folder,dict(extra or {},sources=source_pins()))


def install(c):
    import evaluation.h4.server as server
    import evaluation.h4.analysis as analysis
    from .protocol import require_freeze
    server.Engine=FixedEngine;analysis.require_freeze=require_freeze
    server.manifest=fixed_manifest
