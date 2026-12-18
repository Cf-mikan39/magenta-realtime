#!/usr/bin/env bash
set -euo pipefail
H1_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${H1_PYTHON:-$H1_SCRIPT_DIR/../../.venv/bin/python}" -B "$H1_SCRIPT_DIR/h1_multimodal_benchmark.py" "$@"
