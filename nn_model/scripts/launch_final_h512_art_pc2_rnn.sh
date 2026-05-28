#!/usr/bin/env bash
# PC2: train B-matched ART RNN (art_rnn_H512_p28_B10927 + art_rnn_H512_p28_B12117).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/home/tfg/miniconda3/envs/parti_nn/bin/python}"
export PYTHONPATH="$REPO_ROOT/src"
cd "$REPO_ROOT"

GRID_DIR="$REPO_ROOT/runs/grids/final_h512_art/pc2_rnn"
mkdir -p "$GRID_DIR"

ONLY="art_rnn_H512_p28_B10927,art_rnn_H512_p28_B12117"

echo "Preflight: parameter ledger (B convention)"
"$PY" scripts/print_h512_param_ledger_b.py | tail -20

echo ""
echo "Starting ART RNN B-match grid..."
nohup "$PY" scripts/train_grid_final_h512_art.py \
  --manifest grids/final_h512_art_pc2_rnn_manifest.json \
  --grid-dir "$GRID_DIR" \
  --only "$ONLY" \
  > "$GRID_DIR/launch.log" 2>&1 &

echo $! > "$GRID_DIR/launch.pid"
echo "Started PID=$(cat "$GRID_DIR/launch.pid")"
echo "  log:     $GRID_DIR/launch.log"
echo "  summary: $GRID_DIR/grid_summary.csv"
echo ""
echo "Monitor: tail -f $GRID_DIR/launch.log"
