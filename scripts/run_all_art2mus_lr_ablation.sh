#!/usr/bin/env bash
# Art2Mus LR ablation: sequential GPU training, using existing launcher.
# Place this file in magenta-realtime/scripts/ or at the repository root.
# Run: ./scripts/run_all_art2mus_lr_ablation.sh
# Optional: DEVICE=cuda:1 ./scripts/run_all_art2mus_lr_ablation.sh
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/run_art2mus_lr_ablation.sh" ]]; then
    REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
elif [[ -f "${SCRIPT_DIR}/scripts/run_art2mus_lr_ablation.sh" ]]; then
    REPO_ROOT="${SCRIPT_DIR}"
else
    echo "Error: place this file in the magenta-realtime repository root or scripts/ directory." >&2
    exit 1
fi

cd -- "${REPO_ROOT}"
LAUNCHER="./scripts/run_art2mus_lr_ablation.sh"
DEVICE="${DEVICE:-cuda:0}"
LRS=(3e-4 1e-3 1e-4)

if [[ ! -x "${LAUNCHER}" ]]; then
    echo "Error: ${LAUNCHER} is not executable (try chmod +x scripts/run_art2mus_lr_ablation.sh)." >&2
    exit 1
fi

phase="preflight"
current_lr="-"
trap 'printf "\nError: stopped at %s (LR=%s). Subsequent training runs were NOT started.\n" "$phase" "$current_lr" >&2' ERR

printf 'Art2Mus LR ablation | Device: %s | LR order: %s\n' "$DEVICE" "${LRS[*]}"
echo '== Step 1: Preflight all settings (no training) =='
for current_lr in "${LRS[@]}"; do
    printf '\n>>> Dry-run LR=%s\n' "$current_lr"
    "${LAUNCHER}" "$current_lr" --device "$DEVICE" --dry-run
done

phase="training"
echo
printf '== Step 2: Train all conditions on %s (CLIP -> ImageBind for each LR) ==\n' "$DEVICE"
for current_lr in "${LRS[@]}"; do
    printf '\n>>> Training LR=%s\n' "$current_lr"
    "${LAUNCHER}" "$current_lr" --device "$DEVICE"
done

trap - ERR
echo
echo 'All three LR runs finished successfully.'
echo 'To evaluate and compare, run:'
for current_lr in "${LRS[@]}"; do
    printf './scripts/run_art2mus_lr_ablation.sh %s --stage evaluate\n' "$current_lr"
done
echo './scripts/run_art2mus_lr_ablation.sh --stage compare'
