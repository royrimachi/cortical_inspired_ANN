#!/usr/bin/env bash
# PC1: gru_bio remaining axes (lambda_half + pool_mean_tail).
#
#   cd /home/tfg/TFG/PartI/nn_model
#   bash scripts/launch_gru_remaining_axes_pc1.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -f "$REPO_ROOT/scripts/train_grid_h512_gru_remaining_axes.py" ]; then
  echo "error: missing scripts/train_grid_h512_gru_remaining_axes.py" >&2
  exit 1
fi

if [ -z "${PY:-}" ]; then
  for cand in \
    "${HOME}/miniconda3/envs/parti_nn/bin/python" \
    "/home/tfg/miniconda3/envs/parti_nn/bin/python" \
    "$(command -v python3 2>/dev/null || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      PY="$cand"
      break
    fi
  done
fi
if [ -z "${PY:-}" ] || ! "$PY" -c "import torch" 2>/dev/null; then
  echo "error: set PY=... to a Python with torch (e.g. conda env parti_nn)" >&2
  exit 1
fi

export PYTHONPATH="$REPO_ROOT/src"
MANIFEST="$REPO_ROOT/grids/h512_p28_gru_remaining_axes_split/pc1_manifest.json"
GRID_DIR="$REPO_ROOT/runs/grids/h512_p28_gru_remaining_axes_split/pc1_grid"
REPAIR_PID_FILE="$REPO_ROOT/runs/grids/lr_axis_split/pc1_repair/launch.pid"

CACHE="$REPO_ROOT/../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt"
if [ ! -f "$CACHE" ]; then
  echo "error: missing cache $CACHE" >&2
  exit 1
fi

if [ -f "$REPAIR_PID_FILE" ]; then
  repair_pid="$(tr -d '[:space:]' < "$REPAIR_PID_FILE")"
  if [ -n "$repair_pid" ] && kill -0 "$repair_pid" 2>/dev/null; then
    echo "error: LR-axis repair still running (PID $repair_pid)" >&2
    echo "  Wait for runs/grids/lr_axis_split/pc1_repair/launch.log to finish, then retry." >&2
    exit 1
  fi
fi

echo "REPO_ROOT=$REPO_ROOT"
echo "PY=$PY"
echo "Regenerating manifests..."
"$PY" grids/h512_p28_gru_remaining_axes_split/build_manifests.py
"$PY" -c "import json; j=json.load(open('$MANIFEST')); print('pc1_runs=', len(j['runs']))"

mkdir -p "$GRID_DIR"
echo ""
echo "Starting GRU remaining-axes PC1 grid..."
nohup "$PY" scripts/train_grid_h512_gru_remaining_axes.py \
  --manifest "$MANIFEST" \
  --grid-dir "$GRID_DIR" \
  --skip-complete \
  > "$GRID_DIR/launch.log" 2>&1 &

echo $! > "$GRID_DIR/launch.pid"
echo "Started PID=$(cat "$GRID_DIR/launch.pid")"
echo "  log:     $GRID_DIR/launch.log"
echo "  summary: $GRID_DIR/grid_summary.csv"
echo ""
echo "Monitor: tail -f $GRID_DIR/launch.log"
