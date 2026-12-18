# Image-to-music Projection

Projection converts image features into musical conditions. The Web UI supports four combinations: CLIP or ImageBind, each with Direct-Audio or Direct-Text training.

The `projection/` package provides data preparation, feature caching, training, evaluation, and inference utilities. Image encoders and MRT2 are kept fixed while training a smaller Projection model.

Explore available commands from the repository root:

```bash
python -m projection --help
```

Use `projection/configs/raw.json` or `projection/configs/l2.json` as starting points. Configurations referring to a particular research environment are published as `*.example.json`; copy them to a local configuration and replace paths before use.

Training requires image/audio pairs or image/text teachers appropriate to the chosen method. Datasets, cached features, and trained checkpoints are not included. Keep dataset splits fixed and supply the relevant model resources separately.

For interactive use, register the trained checkpoint, its SHA256, and epoch in `configs/webui/visual.json`, then launch the [Linux Web UI](linux_web_ui.md).
