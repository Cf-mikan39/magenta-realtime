#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."
"${H4_BASE_PYTHON:-../.venv/bin/python}" -m venv ../.venv-h4-browser
../.venv-h4-browser/bin/python -m pip install -r evaluation/h4/browser_requirements.txt
export PLAYWRIGHT_BROWSERS_PATH="$script_dir/../../models/h4_browser"
../.venv-h4-browser/bin/python -m playwright install chromium
bash scripts/run_h4_realtime_benchmark.sh --browser-check
