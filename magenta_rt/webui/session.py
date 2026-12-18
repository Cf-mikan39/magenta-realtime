"""Seven visual methods with the existing prompt mixer and recurrent state."""
import asyncio
import importlib.util
import logging
from pathlib import Path
import time

from magenta_rt.vlm import MODELS
from .backends import vector
from .config import DIRECT

# Load a private copy so extending its catalog cannot change frozen evaluations
# or other applications importing the original VisualSession class.
spec = importlib.util.spec_from_file_location(
    '_webui_legacy_visual', Path(__file__).resolve().parents[1] / 'visual_session.py')
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
legacy.MODELS = {**MODELS, **{key: ('projection', key) for key in DIRECT}}


class VisualSession(legacy.VisualSession):
    def __init__(self, *args, manager, **kwargs):
        self.manager = manager
        self.applied_generation = -1
        self.restore_key = None
        super().__init__(*args, **kwargs)

    def state(self):
        state = super().state()
        direct = self.model in DIRECT
        applied = (self.applied_generation == self.generation if direct else bool(self.tags))
        share = 1 / (self.ratio + 1) if applied and self.enabled else 0
        state.update(condition_applied=applied, kind='projection' if direct else 'vlm',
                     restore_key=self.restore_key if applied and direct else None,
                     effective_vlm_share=share, effective_visual_share=share,
                     effective_normal_share=1-share if self.ratio > 0 else 0)
        return state

    def set_performance(self, solo):
        if self.model in DIRECT:
            # SOLO is a text-encoder modifier, not a transformation of a trained
            # Projection vector. Notes/gate/CFG continue through the normal path.
            self.solo = solo
            return
        super().set_performance(solo)

    def restore(self, tags):
        if self.model not in DIRECT:
            return super().restore(tags)
        if not self.enabled or self.mode != 'still' or not isinstance(tags, dict):
            return
        if not tags.get('restore_key'):
            return
        value = self.manager.restore(self.model, tags.get('restore_key'))
        self.pending = ('direct_restore', self.generation, 0, value, self.model)
        if value is not None:
            self.sequence = 1
        self.event.set()

    async def _direct_apply(self, value, generation, sequence, started):
        value = vector(value)
        if self.closed or generation != self.generation or not self.enabled:
            return
        self.conditioning.set_visual(value[None, :])
        self.applied_generation = generation
        self.restore_key = self.manager.remember(self.model, value)
        await self.send_json({
            'type': 'visual_applied', **self.state(), 'sequence': sequence,
            'elapsed_ms': (time.perf_counter()-started)*1000,
            'prompt_revision': self.conditioning.get().revision})

    async def _run(self):
        while True:
            await self.event.wait()
            self.event.clear()
            job, self.pending = self.pending, None
            if job is None:
                continue
            kind, generation, sequence, data, model = job
            if generation != self.generation or not self.enabled:
                continue
            started = time.perf_counter()
            try:
                if kind == 'frame':
                    await self.send_json({'type': 'visual_processing',
                                          'generation': generation, 'sequence': sequence})
                    result = await self.manager.infer(model, data, self.host, self.timeout)
                    if self.closed or generation != self.generation or not self.enabled:
                        continue
                    if model in DIRECT:
                        if self.manager.config['methods'][model]['space'] == 'musiccoca_text_raw':
                            # Shared LiteRT Mapper is serialized with normal text.
                            def map_text():
                                return self.encoder.mrt._style_model.map_text_embeddings(
                                    result, seed=0, normalize=True)
                            result = await asyncio.get_running_loop().run_in_executor(
                                self.encoder.executor, map_text)
                        await self._direct_apply(result, generation, sequence, started)
                    else:
                        await self._apply(result, generation, sequence, started)
                elif kind == 'direct_restore':
                    if data is None:
                        await self.send_json({'type': 'visual_restore_missing',
                                              **self.state()})
                    else:
                        await self._direct_apply(data, generation, sequence, started)
                else:
                    text = self.tag_text if kind == 'refresh' else ','.join(data)
                    await self._apply(text, generation, sequence, started)
            except Exception as exc:
                if not self.closed and generation == self.generation:
                    # Provider errors may embed request metadata. Display a safe
                    # type, while local validation errors remain actionable.
                    message = (str(exc) if model in DIRECT or isinstance(exc, ValueError)
                               else f'{type(exc).__name__}: 推論先の状態・接続を確認してください')
                    await self.send_json({'type': 'visual_error', **self.state(),
                                          'sequence': sequence, 'message': message})

    async def close(self):
        await super().close()
        try:
            await self.manager.release(self.host)
        except Exception as exc:
            # A stopped Ollama daemon must never bypass producer.stop() in the
            # original stream's finally block. No provider payload in logs.
            logging.getLogger(__name__).warning('Visual cleanup: %s', type(exc).__name__)
