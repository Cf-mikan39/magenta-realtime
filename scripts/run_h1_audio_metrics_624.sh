#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."
metrics_python="${H1_METRICS_PYTHON:-../.venv-h1-metrics/bin/python}"
exec "$metrics_python" -B scripts/h1_audio_metrics_624.py "$@"
