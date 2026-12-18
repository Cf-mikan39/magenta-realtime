#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# No mode argument means dry-run. The Python CLI also requires explicit --run.
exec "${MRT2_PHASE0_PYTHON:-$SCRIPT_DIR/../../.venv/bin/python}" -B \
  "$SCRIPT_DIR/mrt2_mapper_phase0.py" "$@"
