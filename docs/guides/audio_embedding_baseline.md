# Audio embedding utility

`scripts/musiccoca_audio_baseline.py` extracts MusicCoCa audio embeddings from local files and writes a separate result directory. It can also compare or blend audio and text conditions.

With MRT2/MusicCoCa resources already installed, run from the repository root:

```bash
python -m scripts.musiccoca_audio_baseline \
  --audio-dir /path/to/music \
  --output-dir outputs/audio_baseline/run01
```

Use `--help` for file lists, time windows, prompts, and blending options. Choose an unused output directory; the utility preserves existing results. Audio inputs, embeddings, and generated results stay local and are excluded from Git.
