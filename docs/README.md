# Documentation

Start with the repository [README](../README.md) for a feature overview and the introduction video.

## Linux fork

- [Linux Web UI](guides/linux_web_ui.md): launch, visual models, input sources, and basic controls.
- [Image-to-music Projection](guides/image_audio_projection.md): optional training and inference tools.
- [Audio embedding utility](guides/audio_embedding_baseline.md): inspect local audio with MusicCoCa.
- [Model resources](guides/model_resources.md): resources supplied separately from the source code.
- [Research tools](guides/research_tools.md): local settings and configuration examples.

## Upstream documentation

The remaining top-level guides and `apps/` describe the original MRT2 library and applications. Start with [installation](installation.md), [models](models.md), and [inference](inference.md).

The Sphinx site can be built with:

```bash
uv pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

Private working notes in `internal/` and their local compatibility links are excluded from Git and the Sphinx build. Model weights, datasets, audio outputs, API responses, and experiment results are not part of the public documentation.
