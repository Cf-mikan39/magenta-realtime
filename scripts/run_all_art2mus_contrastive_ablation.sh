#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/../../.venv-projection/bin/python" -B "$SCRIPT_DIR/art2mus_contrastive_ablation.py" --batch "$@"
