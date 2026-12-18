#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."
exec "${H3_PYTHON:-../.venv/bin/python}" -B scripts/h3_stability_benchmark.py "$@"
