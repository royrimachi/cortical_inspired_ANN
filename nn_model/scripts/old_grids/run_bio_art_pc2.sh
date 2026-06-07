#!/usr/bin/env bash
# Detached artificial grid (no refs.json). Pattern matches run_p28_final_grid.sh / run_thesis_night_grid_16.sh.
#
# Usage (lr=1e-3, RNN grad_clip=10.0, early stopping patience=20 are defaults):
#   EPOCHS_A=150 EPOCHS_B=150 RUN_DATE=20260526 DEVICE=cuda bash scripts/run_bio_art_pc2.sh
#   EPOCHS_A=150 EPOCHS_B=150 bash scripts/run_bio_art_pc2.sh --preflight-only
#   FOREGROUND=1 EPOCHS_A=3 EPOCHS_B=3 bash scripts/run_bio_art_pc2.sh   # debug, stays attached
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ARTIFACTS="${ARTIFACTS_DIR:-${ARTIFACTS:-$ROOT/../cortical_v2_prep/artifacts}}"
RUN_DATE="${RUN_DATE:-$(date +%Y%m%d)}"
DEVICE="${DEVICE:-cuda}"
ARTIFACTS_ARGS=(--artifacts-dir "$ARTIFACTS")

if [[ -z "${EPOCHS_A:-}" || -z "${EPOCHS_B:-}" ]]; then
  echo "ERROR: set EPOCHS_A and EPOCHS_B (no defaults)." >&2
  echo "  Example: EPOCHS_A=50 EPOCHS_B=10 bash scripts/run_bio_art_pc2.sh" >&2
  exit 1
fi

if [[ ! -f "$ARTIFACTS/pmnist_cache_p16.pt" || ! -f "$ARTIFACTS/pmnist_cache_p28.pt" ]]; then
  echo "ERROR: missing p-MNIST caches under $ARTIFACTS" >&2
  echo "  Build: cd ../cortical_v2_prep && cortical-v2-prep build_mnist_cache --all-chunks" >&2
  exit 1
fi

mkdir -p "$ROOT/runs/artificial"
LOG_FILE="${LOG_FILE:-$ROOT/runs/artificial/grid_${RUN_DATE}.log}"

echo "=== Preflight (RUN_DATE=${RUN_DATE}) ==="
env PYTHONUNBUFFERED=1 PYTHONPATH=src python -u scripts/preflight_artificial_grid.py \
  --run-date "${RUN_DATE}" \
  "${ARTIFACTS_ARGS[@]}"

if [[ "${1:-}" == "--preflight-only" ]]; then
  echo "Preflight OK."
  exit 0
fi

TRAIN_CMD=(
  env PYTHONUNBUFFERED=1 PYTHONPATH=src python -u scripts/train_artificial_grid.py
  --pixels-per-step 16,28
  --match A,B
  --model-type gru,rnn
  --epochs-a "${EPOCHS_A}"
  --epochs-b "${EPOCHS_B}"
  --device "${DEVICE}"
  --run-date "${RUN_DATE}"
)
if [[ ${#ARTIFACTS_ARGS[@]} -gt 0 ]]; then
  TRAIN_CMD+=("${ARTIFACTS_ARGS[@]}")
fi

if [[ "${FOREGROUND:-0}" == "1" ]]; then
  echo ""
  echo "=== Training grid (foreground, EPOCHS_A=${EPOCHS_A} EPOCHS_B=${EPOCHS_B}) ==="
  "${TRAIN_CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
  echo ""
  echo "Done. Manifest: runs/artificial/grid_manifest_${RUN_DATE}.json"
  echo "Log: ${LOG_FILE}"
  exit 0
fi

echo ""
echo "=== Starting detached training (EPOCHS_A=${EPOCHS_A} EPOCHS_B=${EPOCHS_B}) ==="
echo "  log=${LOG_FILE}"

nohup "${TRAIN_CMD[@]}" >> "${LOG_FILE}" 2>&1 &

echo "PID=$!"
echo "tail -f ${LOG_FILE}"
echo "Manifest (when done): runs/artificial/grid_manifest_${RUN_DATE}.json"
echo "Checkpoints: runs/artificial/{gru,rnn}/{A,B}/p*_${RUN_DATE}/"
