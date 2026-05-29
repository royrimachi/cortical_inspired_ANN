#!/usr/bin/env bash
# PC2: train B-matched ART GRU (art_gru_H512_p28_B11951 + art_gru_H512_p28_B13141).
#
# Run from repo root:
#   cd PartI/nn_model
#   bash scripts/launch_final_h512_art_pc2_gru.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -f "$REPO_ROOT/scripts/train_grid_final_h512_art.py" ]; then
  echo "error: missing scripts/train_grid_final_h512_art.py under $REPO_ROOT" >&2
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
GRID_DIR="$REPO_ROOT/runs/grids/final_h512_art/pc2_gru"
mkdir -p "$GRID_DIR"

CACHE="$REPO_ROOT/../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt"
if [ ! -f "$CACHE" ]; then
  echo "error: missing cache $CACHE" >&2
  exit 1
fi

ONLY="art_gru_H512_p28_B11951,art_gru_H512_p28_B13141"

echo "REPO_ROOT=$REPO_ROOT"
echo "PY=$PY"
echo "Preflight: GRU B-match sizing (see print_h512_param_ledger_b.py --gru)"
"$PY" scripts/print_h512_param_ledger_b.py --gru 2>/dev/null | tail -25 || \
  "$PY" scripts/print_h512_param_ledger_b.py | tail -25

echo ""
echo "Starting ART GRU B-match grid..."
nohup "$PY" scripts/train_grid_final_h512_art.py \
  --manifest grids/final_h512_art_pc2_gru_manifest.json \
  --grid-dir "$GRID_DIR" \
  --only "$ONLY" \
  > "$GRID_DIR/launch.log" 2>&1 &

echo $! > "$GRID_DIR/launch.pid"
echo "Started PID=$(cat "$GRID_DIR/launch.pid")"
echo "  log:     $GRID_DIR/launch.log"
echo "  summary: $GRID_DIR/grid_summary.csv"
echo ""
echo "Monitor: tail -f $GRID_DIR/launch.log"
