"""Opt-in application; do not mutate any frozen experiment module globals."""
import contextlib
from functools import partial
from pathlib import Path
import types

from magenta_rt.vlm import MODELS
from .assets import resources, replace_once
from .backends import BackendManager
from .config import DEFAULT, ROOT, load
from .recording import AsyncRecorder
from .session import VisualSession


def runtime(config_path=DEFAULT):
    config_path = Path(config_path).resolve()
    config = load(config_path)
    source_path = ROOT / 'scripts/jax_realtime_web.py'
    source = source_path.read_text()
    # Only disk recording calls change; the generator, scheduler, FIFO, style
    # mixing, masks and control protocol remain the original implementation.
    for name in ('start', 'stop', 'write'):
        old = 'recorder.' + name + '('
        if old not in source:
            raise ValueError('Recording integration changed: ' + name)
        # start/stop have no args; write takes one samples variable.
        original = old + ('samples)' if name == 'write' else ')')
        replacement = '(await recorder.a' + name + '(' + ('samples))' if name == 'write' else '))')
        source = source.replace(original, replacement)
    source = replace_once(source, '''    recording = (await recorder.astop())
    if recording_was_active''', '''    recording = (await recorder.astop())
    await recorder.aclose()
    if recording_was_active''')
    # ASGI shutdown/disconnect cancellation must not interrupt model/recording
    # cleanup. Stop generation immediately, then drain visual I/O safely.
    begin = source.index('  finally:\n    for task in tasks:')
    end = source.index('\n\nasync def _send_audio(', begin)
    cleanup = source[begin + len('  finally:\n'):end]
    source = source[:begin] + '''  finally:
    import anyio
    with anyio.CancelScope(shield=True):
      if producer is not None:
        producer.stop()
''' + '\n'.join('  ' + line if line else line for line in cleanup.split('\n')) + source[end:]
    module = types.ModuleType('_mrt2_production_webui')
    module.__file__ = str(source_path)
    exec(compile(source, str(source_path), 'exec'), module.__dict__)
    module.WavRecorder = AsyncRecorder
    module.MODELS = {**MODELS, **{key: ('projection', value['label'])
                                for key, value in config['methods'].items()}}
    original_app = module.create_app

    def create_app(**kwargs):
        from starlette.responses import Response
        manager = BackendManager(config, config_path)
        module.VisualSession = partial(VisualSession, manager=manager)
        app = original_app(**kwargs)
        app.state.visual_manager = manager
        content = resources(config)

        @app.middleware('http')
        async def visual_assets(request, call_next):
            if request.method in ('GET', 'HEAD') and request.url.path in content:
                body, media = content[request.url.path]
                return Response('' if request.method == 'HEAD' else body,
                                media_type=media, headers={'Cache-Control': 'no-store'})
            return await call_next(request)

        original_lifespan = app.router.lifespan_context

        @contextlib.asynccontextmanager
        async def lifespan(app):
            try:
                async with original_lifespan(app):
                    yield
            finally:
                await manager.close()

        app.router.lifespan_context = lifespan
        return app

    module.create_app = create_app
    return module


def create_app(*, visual_config=DEFAULT, **kwargs):
    return runtime(visual_config).create_app(**kwargs)
