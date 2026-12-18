#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${MRT2_AUDIO_PYTHON:-$SCRIPT_DIR/../../.venv/bin/python}" -B "$SCRIPT_DIR/museva_direct_audio.py" "$@"
