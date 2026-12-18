![Web UI overview](docs/images/webui.png)

[▶ Watch the introduction video — MRT2 for Linux (MP4, 2:04)](docs/video/MRT2_for_Linux_紹介動画.mp4)

# Magenta RealTime 2 — Linux Web UI & Visual Music Control

A research fork of [Google Magenta RealTime 2](https://github.com/magenta/magenta-realtime) for generating and controlling music in real time on a Linux/NVIDIA GPU server, through a browser.

Change the music with text, an image, your camera, or a shared screen while playback continues.

## Features

- **Real-time music in your browser:** Generate music on a Linux server and listen from your computer.
- **Text controls:** Blend musical prompts using sliders and a 2D surface. Adjust the sound during playback.
- **Three visual input modes:** Use a still image, share a screen, or capture camera snapshots. Choose a refresh interval or update automatically after each inference finishes.
- **Three VLM options:** Gemini API, local Gemma 4 E4B, or local Qwen3.5-4B. The model describes the image as musical style tags. **Gemma is the default.**
- **Four Projection options:** CLIP or ImageBind, each with Direct-Audio and Direct-Text models, can turn images into musical conditions without a VLM conversation.
- **Flexible blending:** Combine text and visual conditions, or use visual conditions alone.
- **Performance controls:** MIDI, modulation, hand controls, Jam/Solo modes, and WAV recording/export.

## Explore the Web UI

Move between prompts on the 2D surface, adjust their weights, and listen to the music change.

![2D surface and sliders](docs/images/2dsurface.png)

Visual control accepts uploaded images, camera snapshots, and screen sharing. All three modes use the same model selector.

![Visual-to-music interface](docs/images/vlm.png)

Hand controls offer another way to interact with the music.

![Hand interaction](docs/images/landmark.png)

## Get started

You need a Linux server with a suitable NVIDIA GPU, a configured Python/JAX environment, and the MRT2 model resources. Follow the [installation guide](docs/installation.md) and [model setup](docs/models.md) first.

From this repository's root, launch the current Web UI:

```bash
python scripts/jax_realtime_web_visual.py \
  --model mrt2_small \
  --host 127.0.0.1 --port 8001 \
  --ollama-host http://127.0.0.1:11434
```

Open **http://127.0.0.1:8001**. For a remote server, forward port 8001 over SSH or VS Code Remote SSH.

Text controls work without a visual model. For visual control:

- **Gemma / Qwen:** Run Ollama on the server with `gemma4:e4b` or `qwen3.5:4b` installed. Match `--ollama-host` to your Ollama address.
- **Gemini:** Set `GEMINI_API_KEY` in the server's environment. Selected images are sent to the Gemini API.
- **Projection:** Supply the corresponding image encoder and trained Projection checkpoint, and configure their paths in `configs/webui/visual.json`. These weights are **not included** in this repository.

Camera and screen sharing require browser permission and a localhost or HTTPS connection. Choose an image source and model, start visual input, then start playback.

See the [Web UI guide](docs/guides/linux_web_ui.md) for setup and basic controls.

## Repository guide

| Directory | Contents |
|---|---|
| `magenta_rt/` | Music generation and Web UI backend |
| `examples/linux_web/`, `examples/linux_web_projection/` | Browser interface |
| `configs/webui/` | Visual model settings |
| `projection/` | Image-to-music Projection tools |
| `evaluation/` | Research evaluation tools |
| `scripts/` | Launchers and utilities |
| `docs/` | Public guides, screenshots, and introduction video |

Model weights, datasets, generated recordings, and local research notes are kept separately. For optional research tooling and configuration templates, see the [documentation overview](docs/README.md).

## Upstream and license

This is an independent research fork of Google Magenta RealTime 2. The original model, inference library, and official applications are maintained in the [upstream repository](https://github.com/magenta/magenta-realtime).

See [LICENSE](LICENSE) for the source-code license and [MODEL.md](MODEL.md) for the original model information and attribution. Additional models and datasets have their own terms. For the original research, see the upstream citation instructions and [Live Music Models technical report](https://arxiv.org/abs/2508.04651).
