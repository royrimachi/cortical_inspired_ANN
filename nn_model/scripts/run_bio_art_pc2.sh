#!/usr/bin/env bash
# Plug-and-play artificial grid for PC2 (no refs.json, no biological runs).
# Requires EPOCHS_A and EPOCHS_B to be set explicitly.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

RUN_DATE="${RUN_DATE:-$(date +%Y%m%d)}"
DEVICE="${DEVICE:-cuda}"

if [[ -z "${EPOCHS_A:-}" || -z "${EPOCHS_B:-}" ]]; then
  echo "ERROR: set EPOCHS_A and EPOCHS_B before running (no defaults)." >&2
  echo "  Example: EPOCHS_A=50 EPOCHS_B=10 bash scripts/run_bio_art_pc2.sh" >&2
  exit 1
fi

mkdir -p runs/artificial
LOG="runs/artificial/grid_${RUN_DATE}.log"

echo "=== Preflight (RUN_DATE=${RUN_DATE}) ===" | tee "${LOG}"
python scripts/preflight_artificial_grid.py --run-date "${RUN_DATE}" | tee -a "${LOG}"

echo "" | tee -a "${LOG}"
echo "=== Training grid (EPOCHS_A=${EPOCHS_A} EPOCHS_B=${EPOCHS_B}) ===" | tee -a "${LOG}"

python scripts/train_artificial_grid.py \
  --pixels-per-step 16,28 \
  --match A,B \
  --model-type gru,rnn \
  --epochs-a "${EPOCHS_A}" \
  --epochs-b "${EPOCHS_B}" \
  --device "${DEVICE}" \
  --run-date "${RUN_DATE}" \
  2>&1 | tee -a "${LOG}"

echo "" | tee -a "${LOG}"
echo "Done. Manifest: runs/artificial/grid_manifest_${RUN_DATE}.json" | tee -a "${LOG}"
echo "Checkpoints: runs/artificial/{gru,rnn}/{A,B}/p*_${RUN_DATE}/" | tee -a "${LOG}"
