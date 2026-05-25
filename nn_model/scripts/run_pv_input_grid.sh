#!/usr/bin/env bash
# Feedforward inhibition experiment: add L4_PV to thalamic targets.
# Same W_bio/topology, same readout (L23_PC + L5_PC), only input routing changes.
#
# Usage:
#   EPOCHS=150 DEVICE=cuda bash scripts/run_pv_input_grid.sh
#   EPOCHS=150 bash scripts/run_pv_input_grid.sh --preflight-only
#   FOREGROUND=1 EPOCHS=3 bash scripts/run_pv_input_grid.sh   # debug, stays attached
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ARTIFACTS="${ARTIFACTS:-$ROOT/../cortical_v2_prep/artifacts}"
TAU_JSON="${TAU_JSON:-$ROOT/../brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json}"
RUNS_ROOT="${RUNS_ROOT:-$ROOT/runs/v2_grid_pv_input}"
EPOCHS="${EPOCHS:-150}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"
ONLY="${ONLY:-}"
PIXELS="${PIXELS:-16}"

unset PARTI_TAU_M_JSON || true

if [[ ! -f "$ARTIFACTS/pmnist_cache_p${PIXELS}.pt" ]]; then
  echo "ERROR: missing $ARTIFACTS/pmnist_cache_p${PIXELS}.pt" >&2
  echo "Build: cd ../cortical_v2_prep && cortical-v2-prep build_mnist_cache --pixels-per-step ${PIXELS}" >&2
  exit 1
fi

mkdir -p "$RUNS_ROOT"

THALAMIC_TARGETS=(--thalamic-targets L4_PC L6_PC L4_PV)

ONLY_ARGS=()
if [[ -n "$ONLY" ]]; then
  ONLY_ARGS=(--only "$ONLY")
fi

TAU_ARGS=()
if [[ -f "$TAU_JSON" ]]; then
  TAU_ARGS=(--tau-json "$TAU_JSON" --require-tau-json)
fi

echo "=== Preflight (PV-input experiment, p=${PIXELS}) ==="
env PYTHONUNBUFFERED=1 PYTHONPATH=src python -u scripts/train_grid_thesis.py \
  --artifacts-dir "$ARTIFACTS" \
  --runs-root "$RUNS_ROOT" \
  --pixels-per-step "$PIXELS" \
  --device "$DEVICE" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  "${TAU_ARGS[@]}" \
  "${THALAMIC_TARGETS[@]}" \
  --preflight-only

if [[ "${1:-}" == "--preflight-only" ]]; then
  echo "Preflight OK."
  exit 0
fi

TRAIN_CMD=(
  env PYTHONUNBUFFERED=1 PYTHONPATH=src python -u scripts/train_grid_thesis.py
  --artifacts-dir "$ARTIFACTS"
  --runs-root "$RUNS_ROOT"
  --pixels-per-step "$PIXELS"
  --device "$DEVICE"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  "${TAU_ARGS[@]}"
  "${THALAMIC_TARGETS[@]}"
  "${ONLY_ARGS[@]}"
)

if [[ "${FOREGROUND:-0}" == "1" ]]; then
  echo ""
  echo "=== Training grid (foreground, epochs=${EPOCHS}) ==="
  echo "  thalamic_targets: L4_PC L6_PC L4_PV"
  "${TRAIN_CMD[@]}" 2>&1 | tee -a "$RUNS_ROOT/grid.log"
  echo ""
  echo "Done. Summary: $RUNS_ROOT/grid_summary.csv"
  exit 0
fi

echo ""
echo "=== Starting detached PV-input grid (epochs=${EPOCHS}) ==="
echo "  thalamic_targets: L4_PC L6_PC L4_PV"
echo "  log=$RUNS_ROOT/grid.log"

nohup "${TRAIN_CMD[@]}" >> "$RUNS_ROOT/grid.log" 2>&1 &

echo "PID=$! log=$RUNS_ROOT/grid.log"
echo "Monitor: tail -f $RUNS_ROOT/grid.log"
echo "Summary: cat $RUNS_ROOT/grid_summary.csv"
