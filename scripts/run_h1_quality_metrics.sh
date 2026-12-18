#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
export PYTHONUNBUFFERED=1
exec "$repo_dir/../.venv-h1-quality-audiobox/bin/python" scripts/h1_quality_metrics.py "$@"
