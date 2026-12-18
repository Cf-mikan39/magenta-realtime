# Linux Web UI

The browser controls a music generator running on a Linux/NVIDIA GPU server. You can use text alone, add visual conditions, or use visuals alone.

## Launch

Install the optional Web UI packages in your configured MRT2 environment:

```bash
uv pip install -e '.[jax,realtime,visual,gemini]'
```

Configure a compatible CUDA/JAX setup and obtain the MRT2 resources using the [installation](../installation.md) and [model](../models.md) guides.

From the repository root:

```bash
python scripts/jax_realtime_web_visual.py \
  --model mrt2_small --host 127.0.0.1 --port 8001 \
  --ollama-host http://127.0.0.1:11434
```

Open <http://127.0.0.1:8001>. For a remote server, forward port 8001 using VS Code Remote SSH, or:

```bash
ssh -N -L 8001:127.0.0.1:8001 USER@GPU_SERVER
```

The server is intended for local access or an SSH tunnel; it does not provide public user authentication.

## Choose a visual model

| Option | Requirements |
|---|---|
| Gemma, the default | Ollama with `gemma4:e4b` |
| Qwen | Ollama with `qwen3.5:4b` |
| Gemini | Server environment variable `GEMINI_API_KEY` |
| CLIP Direct-Audio / Direct-Text | CLIP weights and the corresponding trained Projection checkpoint |
| ImageBind Direct-Audio / Direct-Text | ImageBind weights and the corresponding trained Projection checkpoint |

For Projection, configure `configs/webui/visual.json`. Paths are relative to the repository root. Supply your own checkpoint and its actual SHA256/epoch; the example catalog refers to research checkpoints that are not distributed here. The Projection backend uses a separate Python environment and needs the dependencies listed under `projection/`.

Text and VLM use do not require a Projection checkpoint. A Projection choice needs valid resources before it can run. See [model resources](model_resources.md).

## Use the controls

1. Add text prompts and set their weights with sliders or the 2D surface.
2. For visual control, choose one source: a still image, screen sharing, or a camera.
3. Select a model and start visual input. A still image is processed once. Screen/camera snapshots refresh at your chosen interval, or automatically after the previous inference completes.
4. Start playback. You can continue changing prompts, visual sources, and models while music plays.
5. Adjust the text-to-visual ratio. `0:1` uses visual conditions alone and allows all normal text sliders to be zero.

VLMs display musical style tags; Projection models apply a visual condition without generating tags. The VLM control also lets you decide whether to accept an output containing more than five tags.

Use the recording controls to save and download WAV audio. MIDI, hand controls, modulation, and Jam/Solo controls are available in the interface.

Camera/screen sharing require permission and localhost or HTTPS. Local VLMs process snapshots on your server; choosing Gemini sends snapshots to the API. Keep API keys in the server environment, outside committed files.
