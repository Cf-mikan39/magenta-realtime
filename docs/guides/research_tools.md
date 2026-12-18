# Optional research tools

The `projection/`, `evaluation/`, and `scripts/` directories contain offline training and evaluation tools used alongside the Web UI. They need additional dependencies, locally obtained models, and datasets; they are not required for normal text/VLM playback.

Machine-specific experiment configurations are kept local. Portable copies use the suffix `.example.json`. Copy the relevant example to the corresponding `.json` name and replace `/path/to/...` placeholders before preparing a new experiment. Do not replace a frozen configuration belonging to an existing experiment.

Examples include:

- `evaluation/h1/configs/benchmark.example.json` and `models.example.json`.
- `evaluation/h1/metrics/configs/audio_metrics.example.json`.
- `evaluation/h1_quality/config.example.json`.
- `projection/configs/direct_text/museva_phase1.example.json`.
- `projection/configs/direct_audio/museva/museva_audio_pipeline.example.json`.

Historical experiment IDs, model hashes, and pipeline defaults are retained for provenance. They do not make the original private datasets, caches, or results available. Some historical helper scripts still assume the original local research layout. Prepare a new registration and freeze for your own environment rather than reusing another installation's saved contracts.

H3 image perturbations use a separate upstream checkout; see [third-party setup](../../third_party/README.md). The code does not automatically start Test inference merely by being installed.

Private working notes are excluded from Git and Sphinx. Public guides describe reusable functionality; local run logs and unpublished result narratives are kept separately.
