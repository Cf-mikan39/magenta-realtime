#!/usr/bin/env bash
# User-run main training; no training starts when requesting --help/--dry-run.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECTION_PYTHON="${PROJECTION_PYTHON:-$SCRIPT_DIR/../../.venv-projection/bin/python}"
if [[ ! -x "$PROJECTION_PYTHON" ]]; then
  echo "Projection Python not found: $PROJECTION_PYTHON" >&2
  exit 1
fi
exec "$PROJECTION_PYTHON" -B "$SCRIPT_DIR/art2mus_projection_train.py" "$@"
