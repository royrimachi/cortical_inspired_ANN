#!/usr/bin/env bash
# PC2: gru_bio remaining axes (tau_extracted + output_pc_minus_l4).
#
#   cd ~/cortical_inspired_ANN/nn_model
#   bash scripts/launch_gru_remaining_axes_pc2.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -f "$REPO_ROOT/scripts/train_grid_h512_gru_remaining_axes.py" ]; then
  echo "error: missing scripts/train_grid_h512_gru_remaining_axes.py under $REPO_ROOT" >&2
  echo "  On PC2: cd ~/cortical_inspired_ANN/nn_model && git pull" >&2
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
MANIFEST="$REPO_ROOT/grids/h512_p28_gru_remaining_axes_split/pc2_manifest.json"
GRID_DIR="$REPO_ROOT/runs/grids/h512_p28_gru_remaining_axes_split/pc2_grid"

CACHE="$REPO_ROOT/../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt"
TAU_JSON="$REPO_ROOT/../brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json"
if [ ! -f "$CACHE" ]; then
  echo "error: missing cache $CACHE" >&2
  exit 1
fi
if [ ! -f "$TAU_JSON" ]; then
  echo "error: missing tau config $TAU_JSON (required for tau_extracted run)" >&2
  exit 1
fi

echo "REPO_ROOT=$REPO_ROOT"
echo "PY=$PY"
echo "Regenerating manifests..."
"$PY" grids/h512_p28_gru_remaining_axes_split/build_manifests.py
"$PY" -c "import json; j=json.load(open('$MANIFEST')); print('pc2_runs=', len(j['runs']))"

mkdir -p "$GRID_DIR"
echo ""
echo "Starting GRU remaining-axes PC2 grid..."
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
