#!/usr/bin/env bash
set -euo pipefail
performance_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$performance_script_dir/.."
performance_python="${H1_PERFORMANCE_PYTHON:-../.venv-h1-metrics/bin/python}"
exec "$performance_python" -B scripts/h1_performance_check.py "$@"
