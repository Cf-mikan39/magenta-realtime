#!/usr/bin/env bash
set -euo pipefail
h1_setup_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$h1_setup_dir/.."
exec "${H1_SETUP_PYTHON:-../.venv/bin/python}" -B "$h1_setup_dir/setup_h1_audio_metrics.py" "$@"
