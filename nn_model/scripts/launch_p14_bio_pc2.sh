#!/usr/bin/env bash
# PC2: p14 baseline BIO run (rnn_bio_full only)
#   cd PartI/nn_model
#   bash scripts/launch_p14_bio_pc2.sh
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
  echo "error: set PY=... to a Python with torch" >&2
  exit 1
fi

CACHE="$REPO_ROOT/../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p14.pt"
if [ ! -f "$CACHE" ]; then
  echo "error: missing p14 cache: $CACHE" >&2
  echo "To create it (after your confirmation):" >&2
  echo "  bash scripts/build_pmnist_cache_p14.sh" >&2
  exit 3
fi

export PYTHONPATH="$REPO_ROOT/src"
MANIFEST="$REPO_ROOT/grids/p14_baseline_split/pc2_manifest.json"
GRID_DIR="$REPO_ROOT/runs/grids/p14_baseline_split/pc2_grid"
ONLY="rnn_bio_full_H512_p14_fixedk_pure_builtin_baseline"

mkdir -p "$GRID_DIR"
echo "REPO_ROOT=$REPO_ROOT"
echo "PY=$PY"
echo "MANIFEST=$MANIFEST"
echo "GRID_DIR=$GRID_DIR"

echo "Starting p14 BIO PC2 grid..."
nohup "$PY" scripts/train_grid_h512_gru_remaining_axes.py \
  --manifest "$MANIFEST" \
  --grid-dir "$GRID_DIR" \
  --only "$ONLY" \
  > "$GRID_DIR/launch.log" 2>&1 &

echo $! > "$GRID_DIR/launch.pid"
echo "Started PID=$(cat "$GRID_DIR/launch.pid")"
echo "  log:     $GRID_DIR/launch.log"
echo "  summary: $GRID_DIR/grid_summary.csv"
echo "Monitor: tail -f $GRID_DIR/launch.log"
