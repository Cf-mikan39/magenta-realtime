#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."
exec "${H4_PYTHON:-../.venv/bin/python}" -B scripts/fixed_h4_realtime_benchmark.py "$@"
