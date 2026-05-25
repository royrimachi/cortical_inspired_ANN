#!/usr/bin/env bash
# I/O routing configuration grid: 5 biologically motivated thalamic-input /
# readout combinations, each trained as a single GRU-bio run (P28_Base
# hyperparams: lr=1e-3, lambda=1.0, pool=last, p=28).
#
# Usage:
#   EPOCHS=150 DEVICE=cuda bash scripts/run_io_config_grid.sh
#   EPOCHS=150 bash scripts/run_io_config_grid.sh --preflight-only
#   ONLY_CONFIGS=ffi,deep_bypass EPOCHS=150 DEVICE=cuda bash scripts/run_io_config_grid.sh
#   FOREGROUND=1 EPOCHS=3 bash scripts/run_io_config_grid.sh   # debug
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ARTIFACTS="${ARTIFACTS:-$ROOT/../cortical_v2_prep/artifacts}"
TAU_JSON="${TAU_JSON:-$ROOT/../brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json}"
GRID_ROOT="${GRID_ROOT:-$ROOT/runs/v2_io_grid}"
EPOCHS="${EPOCHS:-150}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"
PIXELS="${PIXELS:-28}"

unset PARTI_TAU_M_JSON || true

if [[ ! -f "$ARTIFACTS/pmnist_cache_p${PIXELS}.pt" ]]; then
  echo "ERROR: missing $ARTIFACTS/pmnist_cache_p${PIXELS}.pt" >&2
  echo "Build: cd ../cortical_v2_prep && cortical-v2-prep build_mnist_cache --pixels-per-step ${PIXELS}" >&2
  exit 1
fi

TAU_ARGS=()
if [[ -f "$TAU_JSON" ]]; then
  TAU_ARGS=(--tau-json "$TAU_JSON")
fi

# ---------------------------------------------------------------------------
# I/O configurations: tag -> (thalamic_targets) (readout_bins)
# ---------------------------------------------------------------------------
CONFIG_TAGS=(baseline ffi deep_bypass subcort_out full_canon)

declare -A THAL
THAL[baseline]="L4_PC L6_PC"
THAL[ffi]="L4_PC L6_PC L4_PV"
THAL[deep_bypass]="L4_PC L6_PC L5_PC"
THAL[subcort_out]="L4_PC L6_PC L4_PV"
THAL[full_canon]="L4_PC L6_PC L4_PV L5_PC"

declare -A ROUT
ROUT[baseline]="L23_PC L5_PC"
ROUT[ffi]="L23_PC L5_PC"
ROUT[deep_bypass]="L23_PC L5_PC"
ROUT[subcort_out]="L5_PC L6_PC"
ROUT[full_canon]="L23_PC L5_PC"

declare -A DESC
DESC[baseline]="Control (canonical L4+L6 input, L23+L5 readout)"
DESC[ffi]="Feedforward inhibition: +L4_PV thalamic input"
DESC[deep_bypass]="Deep bypass: +L5_PC thalamic input (Constantinople & Bruno 2013)"
DESC[subcort_out]="Subcortical/corticothalamic readout: L5_PC+L6_PC (no L23)"
DESC[full_canon]="Full canonical: +L4_PV +L5_PC thalamic input"

# Optional filter: ONLY_CONFIGS=ffi,deep_bypass
if [[ -n "${ONLY_CONFIGS:-}" ]]; then
  IFS=',' read -ra SELECTED <<< "$ONLY_CONFIGS"
  FILTERED=()
  for s in "${SELECTED[@]}"; do
    s="${s// /}"
    found=0
    for t in "${CONFIG_TAGS[@]}"; do
      if [[ "$t" == "$s" ]]; then found=1; break; fi
    done
    if [[ $found -eq 0 ]]; then
      echo "ERROR: unknown config '$s'. Valid: ${CONFIG_TAGS[*]}" >&2
      exit 1
    fi
    FILTERED+=("$s")
  done
  CONFIG_TAGS=("${FILTERED[@]}")
fi

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
echo ""
echo "========================================================================"
echo "  I/O CONFIGURATION GRID"
echo "  p=${PIXELS}  epochs=${EPOCHS}  batch=${BATCH_SIZE}  device=${DEVICE}"
echo "  configs: ${CONFIG_TAGS[*]}"
echo "========================================================================"
for tag in "${CONFIG_TAGS[@]}"; do
  echo "  [$tag]  thal=(${THAL[$tag]})  ro=(${ROUT[$tag]})"
  echo "          ${DESC[$tag]}"
done
echo "========================================================================"
echo ""

# ---------------------------------------------------------------------------
# Run each config
# ---------------------------------------------------------------------------
PREFLIGHT_ONLY=0
if [[ "${1:-}" == "--preflight-only" ]]; then
  PREFLIGHT_ONLY=1
fi

SUMMARY_FILE="$GRID_ROOT/io_grid_summary.txt"
mkdir -p "$GRID_ROOT"
: > "$SUMMARY_FILE"

N_OK=0
N_FAIL=0

for tag in "${CONFIG_TAGS[@]}"; do
  RUNS_ROOT="$GRID_ROOT/$tag"
  LOG_FILE="$GRID_ROOT/${tag}.log"
  mkdir -p "$RUNS_ROOT"

  # shellcheck disable=SC2206
  THAL_ARGS=(--thalamic-targets ${THAL[$tag]})
  # shellcheck disable=SC2206
  ROUT_ARGS=(--readout-bins ${ROUT[$tag]})

  TRAIN_CMD=(
    env PYTHONUNBUFFERED=1 PYTHONPATH=src python -u scripts/train_grid_thesis.py
    --artifacts-dir "$ARTIFACTS"
    --runs-root "$RUNS_ROOT"
    --pixels-per-step "$PIXELS"
    --device "$DEVICE"
    --epochs "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    "${TAU_ARGS[@]}"
    "${THAL_ARGS[@]}"
    "${ROUT_ARGS[@]}"
    --only "P${PIXELS}_Base"
  )

  if [[ $PREFLIGHT_ONLY -eq 1 ]]; then
    echo "--- preflight: $tag ---"
    "${TRAIN_CMD[@]}" --preflight-only 2>&1
    echo ""
    continue
  fi

  echo ""
  echo "########################################################################"
  echo "  CONFIG: $tag"
  echo "  ${DESC[$tag]}"
  echo "  thal=(${THAL[$tag]})  ro=(${ROUT[$tag]})"
  echo "  log=$LOG_FILE"
  echo "########################################################################"

  if [[ "${FOREGROUND:-0}" == "1" ]]; then
    if "${TRAIN_CMD[@]}" 2>&1 | tee -a "$LOG_FILE"; then
      echo "  [$tag] OK" | tee -a "$SUMMARY_FILE"
      N_OK=$((N_OK + 1))
    else
      echo "  [$tag] FAILED (exit $?)" | tee -a "$SUMMARY_FILE"
      N_FAIL=$((N_FAIL + 1))
    fi
  else
    if "${TRAIN_CMD[@]}" >> "$LOG_FILE" 2>&1; then
      echo "  [$tag] OK" | tee -a "$SUMMARY_FILE"
      N_OK=$((N_OK + 1))
    else
      echo "  [$tag] FAILED (exit $?)" | tee -a "$SUMMARY_FILE"
      N_FAIL=$((N_FAIL + 1))
    fi
  fi
done

if [[ $PREFLIGHT_ONLY -eq 1 ]]; then
  echo "Preflight OK for all configs."
  exit 0
fi

echo ""
echo "========================================================================"
echo "  I/O GRID COMPLETE  OK=$N_OK  FAILED=$N_FAIL"
echo "========================================================================"
cat "$SUMMARY_FILE"
echo ""
echo "Results:   ls $GRID_ROOT/*/grid_summary.csv"
echo "Logs:      ls $GRID_ROOT/*.log"

exit $N_FAIL
