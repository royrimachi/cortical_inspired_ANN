#!/usr/bin/env bash
# Overnight V2 thesis grid (p=16, fail-safe). Run from PartI/nn_model with parti_nn active.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ARTIFACTS="${ARTIFACTS:-$ROOT/../cortical_v2_prep/artifacts}"
TAU_JSON="${TAU_JSON:-$ROOT/../brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json}"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs/v2_grid_thesis_p16}"
EPOCHS="${EPOCHS:-150}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"
ONLY="${ONLY:-}"

# Builtin τ must be literature defaults, not accidental env override.
unset PARTI_TAU_M_JSON || true

if [[ ! -f "$ARTIFACTS/pmnist_cache_p16.pt" ]]; then
  echo "ERROR: missing $ARTIFACTS/pmnist_cache_p16.pt" >&2
  echo "Build: cd ../cortical_v2_prep && python -m cortical_v2_prep.build_mnist_cache --pixels-per-step 16" >&2
  exit 1
fi

if [[ ! -f "$TAU_JSON" ]]; then
  echo "ERROR: missing extracted tau JSON: $TAU_JSON" >&2
  echo "Expected membrane_tau_ms.json from brain_data_extraction (prod-run)." >&2
  exit 1
fi

mkdir -p "$RUNS_ROOT"

echo "=== Preflight ==="
env PYTHONUNBUFFERED=1 PYTHONPATH=src python -u scripts/train_grid_thesis.py \
  --artifacts-dir "$ARTIFACTS" \
  --runs-root "$RUNS_ROOT" \
  --pixels-per-step 16 \
  --device "$DEVICE" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --tau-json "$TAU_JSON" \
  --require-tau-json \
  --preflight-only

echo ""
echo "=== Starting full thesis grid p=16 ==="
echo "  runs_root=$RUNS_ROOT  epochs=$EPOCHS  batch=$BATCH_SIZE  device=$DEVICE"
echo "  tau_json=$TAU_JSON"
if [[ -n "$ONLY" ]]; then
  echo "  only=$ONLY"
else
  echo "  only=(full grid including P16_Elman)"
fi
echo "  builtin τ: PC=20 PV=10 SST=15 VIP=15 ms (6 runs)"
echo "  extracted τ: P16_TauExt uses HOC-proxy values from JSON (1 run)"
echo ""

ONLY_ARGS=()
if [[ -n "$ONLY" ]]; then
  ONLY_ARGS=(--only "$ONLY")
fi

nohup env PYTHONUNBUFFERED=1 PYTHONPATH=src python -u scripts/train_grid_thesis.py \
  --artifacts-dir "$ARTIFACTS" \
  --runs-root "$RUNS_ROOT" \
  --pixels-per-step 16 \
  --device "$DEVICE" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --tau-json "$TAU_JSON" \
  --require-tau-json \
  "${ONLY_ARGS[@]}" \
  > "$RUNS_ROOT/night.log" 2>&1 &

echo "PID=$! log=$RUNS_ROOT/night.log"
echo "Monitor: tail -f $RUNS_ROOT/night.log"
echo "Summary: cat $RUNS_ROOT/grid_summary.csv"
