# Model resources

This repository distributes implementation code and documentation, not model weights or datasets.

- Obtain MRT2 and MusicCoCa resources using the [upstream model guide](../models.md).
- For local VLMs, install Ollama and obtain the model names shown in the [Web UI guide](linux_web_ui.md).
- For Projection, obtain CLIP or ImageBind resources and supply the corresponding trained Projection checkpoints.
- Optional evaluation models are separate downloads. Their source revisions, checksums, and settings are recorded by the evaluation tools.

Keep large resources outside Git. Configure their locations in your own local settings. Do not put API credentials in JSON configurations; use environment variables such as `GEMINI_API_KEY` and `WANDB_API_KEY` instead.

The source license does not replace the terms of third-party models, datasets, or media. Consult their respective licenses before using or redistributing them. The example screenshots and introduction video are the demo media intentionally included here.
