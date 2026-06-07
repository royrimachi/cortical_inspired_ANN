#!/usr/bin/env bash
# PC1 LR-axis repair: gru_bio lr_up + rnn_bio_full baseline (2 runs only).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/home/tfg/miniconda3/envs/parti_nn/bin/python}"
export PYTHONPATH="$REPO_ROOT/src"
cd "$REPO_ROOT"

GRU_UP="$REPO_ROOT/runs/biological/gru/H512_p28_fixedk_pure_builtin_lr_axis/gru_bio_H512_p28_fixedk_pure_builtin_lr_up"
GRU_PARTIAL="${GRU_UP}_partial_20260528"
REPAIR_LOG_DIR="$REPO_ROOT/runs/grids/lr_axis_split/pc1_repair"
mkdir -p "$REPAIR_LOG_DIR"

echo "Removing incomplete gru lr_up trees (no resume):"
echo "  $GRU_PARTIAL"
echo "  $GRU_UP"
rm -rf "$GRU_PARTIAL" "$GRU_UP"

ONLY="gru_bio_H512_p28_fixedk_pure_builtin_lr_up,rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline"

nohup "$PY" scripts/train_grid_h512_lr_axis_pc1.py \
  --manifest grids/old_grids/lr_axis_split/pc1_repair_manifest.json \
  --grid-dir "$REPAIR_LOG_DIR" \
  --only "$ONLY" \
  > "$REPAIR_LOG_DIR/launch.log" 2>&1 &

echo $! > "$REPAIR_LOG_DIR/launch.pid"
echo "Started PC1 LR-axis repair PID=$(cat "$REPAIR_LOG_DIR/launch.pid")"
echo "  log:     $REPAIR_LOG_DIR/launch.log"
echo "  summary: $REPAIR_LOG_DIR/grid_summary.csv"
echo ""
echo "Monitor: tail -f $REPAIR_LOG_DIR/launch.log"
