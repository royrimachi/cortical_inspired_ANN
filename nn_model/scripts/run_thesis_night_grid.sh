#!/usr/bin/env bash
# Overnight V2 thesis grid (p=28, fail-safe). Run from PartI/nn_model with parti_nn active.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ARTIFACTS="${ARTIFACTS:-$ROOT/../cortical_v2_prep/artifacts}"
TAU_JSON="${TAU_JSON:-$ROOT/../brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json}"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs/v2_grid_thesis_night}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"

unset PARTI_TAU_M_JSON || true

if [[ ! -f "$ARTIFACTS/pmnist_cache_p28.pt" ]]; then
  echo "ERROR: missing $ARTIFACTS/pmnist_cache_p28.pt" >&2
  echo "Build: cd ../cortical_v2_prep && python -m cortical_v2_prep.build_mnist_cache --pixels-per-step 28" >&2
  exit 1
fi

if [[ ! -f "$TAU_JSON" ]]; then
  echo "ERROR: missing extracted tau JSON: $TAU_JSON" >&2
  exit 1
fi

mkdir -p "$RUNS_ROOT"
LOG_FILE="${LOG_FILE:-$ROOT/runs_thesis_night.log}"

echo "Starting thesis grid p=28: runs_root=$RUNS_ROOT epochs=$EPOCHS batch=$BATCH_SIZE device=$DEVICE"
nohup env PYTHONPATH=src python scripts/train_grid_thesis.py \
  --artifacts-dir "$ARTIFACTS" \
  --runs-root "$RUNS_ROOT" \
  --pixels-per-step 28 \
  --device "$DEVICE" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --tau-json "$TAU_JSON" \
  --require-tau-json \
  >> "$LOG_FILE" 2>&1 &

echo "PID=$! log=$LOG_FILE (runs_root=$RUNS_ROOT)"
echo "Morning: cat $RUNS_ROOT/grid_summary.csv && test -f $RUNS_ROOT/grid_errors.log"
