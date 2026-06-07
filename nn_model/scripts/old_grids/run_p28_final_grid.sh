#!/usr/bin/env bash
# GRU-bio p=28 final thesis grid (150 epochs, checkpoint_every=50 via RunSpec default).
# Log file is written under nn_model/ root so nohup is safe if runs_root is recreated.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ARTIFACTS="${ARTIFACTS:-$ROOT/../cortical_v2_prep/artifacts}"
TAU_JSON="${TAU_JSON:-$ROOT/../brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json}"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs/v2_grid_thesis_p28_final}"
EPOCHS="${EPOCHS:-150}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"
LOG_FILE="${LOG_FILE:-$ROOT/runs_p28_final_night.log}"
ONLY="${ONLY:-P28_Base,P28_C,P28_Mem,P28_Stiff,P28_Tail,P28_LRmid,P28_TauExt}"

unset PARTI_TAU_M_JSON || true

if [[ ! -f "$ARTIFACTS/pmnist_cache_p28.pt" ]]; then
  echo "ERROR: missing $ARTIFACTS/pmnist_cache_p28.pt" >&2
  exit 1
fi

echo "=== Preflight (must pass before nohup) ==="
PYTHONUNBUFFERED=1 PYTHONPATH=src python -u scripts/train_grid_thesis.py \
  --artifacts-dir "$ARTIFACTS" \
  --runs-root "$RUNS_ROOT" \
  --pixels-per-step 28 \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --device "$DEVICE" \
  --tau-json "$TAU_JSON" \
  --require-tau-json \
  --only "$ONLY" \
  --preflight-only

if [[ "${1:-}" == "--preflight-only" ]]; then
  echo "Preflight OK."
  exit 0
fi

mkdir -p "$RUNS_ROOT"

echo "Starting GRU p=28 grid: runs_root=$RUNS_ROOT epochs=$EPOCHS log=$LOG_FILE"
nohup env PYTHONUNBUFFERED=1 PYTHONPATH=src python -u scripts/train_grid_thesis.py \
  --artifacts-dir "$ARTIFACTS" \
  --runs-root "$RUNS_ROOT" \
  --pixels-per-step 28 \
  --device "$DEVICE" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --tau-json "$TAU_JSON" \
  --require-tau-json \
  --only "$ONLY" \
  >> "$LOG_FILE" 2>&1 &

echo "PID=$!"
echo "tail -f $LOG_FILE"
echo "Per-run logs: $RUNS_ROOT/grid_summary.csv  $RUNS_ROOT/grid_errors.log"
