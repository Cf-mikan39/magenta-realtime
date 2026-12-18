#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."
review_python="${H1_METRICS_PYTHON:-../.venv-h1-metrics/bin/python}"
exec "$review_python" -B scripts/h1_tag_metrics_review.py "$@"
