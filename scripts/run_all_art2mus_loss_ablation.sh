#!/usr/bin/env bash
# User-run only: all preflights, six sequential trainings, evaluation, comparison.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECTION_PYTHON="${PROJECTION_PYTHON:-$SCRIPT_DIR/../../.venv-projection/bin/python}"
exec "$PROJECTION_PYTHON" -B "$SCRIPT_DIR/art2mus_loss_ablation.py" --batch "$@"
