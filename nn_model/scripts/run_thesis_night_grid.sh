#!/usr/bin/env bash
# Overnight V2 thesis grid (p=28, fail-safe). Run from PartI/nn_model with parti_nn active.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ARTIFACTS="${ARTIFACTS:-$ROOT/../cortical_v2_prep/artifacts}"
TAU_JSON="${TAU_JSON:-$ROOT/../brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json}"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs/v2_grid_thesis_night}"
EPOCHS="${EPOCHS:-100}"
DEVICE="${DEVICE:-cuda}"

if [[ ! -f "$ARTIFACTS/pmnist_cache_p28.pt" ]]; then
  echo "ERROR: missing $ARTIFACTS/pmnist_cache_p28.pt" >&2
  echo "Build: cd ../cortical_v2_prep && python -m cortical_v2_prep.build_mnist_cache --pixels-per-step 28" >&2
  exit 1
fi

if [[ ! -f "$TAU_JSON" ]]; then
  echo "WARNING: missing $TAU_JSON — P28_TauExt will be skipped" >&2
fi

mkdir -p "$RUNS_ROOT"

echo "Starting thesis grid: runs_root=$RUNS_ROOT epochs=$EPOCHS device=$DEVICE"
nohup env PYTHONPATH=src python scripts/train_grid_v2_thesis.py \
  --artifacts-dir "$ARTIFACTS" \
  --runs-root "$RUNS_ROOT" \
  --pixels-per-step 28 \
  --device "$DEVICE" \
  --epochs "$EPOCHS" \
  --tau-json "$TAU_JSON" \
  > "$RUNS_ROOT/night.log" 2>&1 &

echo "PID=$! log=$RUNS_ROOT/night.log"
echo "Morning: cat $RUNS_ROOT/grid_summary.csv && test -f $RUNS_ROOT/grid_errors.log"
