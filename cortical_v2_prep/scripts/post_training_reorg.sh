#!/usr/bin/env bash
set -euo pipefail

# Run this AFTER the v2_grid_L6L5 training finishes.
# It reorganizes artifacts into H512/, updates symlinks, and launches
# the H256 bio training grid + artificial C-match grid.
#
# Usage:
#   bash scripts/post_training_reorg.sh [TRAINING_PID]
#   (default PID: 458 on PC2)

TRAINING_PID="${1:-458}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PREP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ARTIFACTS="$PREP_ROOT/artifacts"
NN_ROOT="$(cd "$PREP_ROOT/../nn_model" && pwd)"

# --- 1. Sanity check: training must be done --------------------------------
if ps -p "$TRAINING_PID" > /dev/null 2>&1; then
    echo "ERROR: PID $TRAINING_PID is still running. Wait for training to finish."
    exit 1
fi
echo "OK: PID $TRAINING_PID not running. Proceeding with reorganization."

# --- 2. Move flat H512 files into artifacts/H512/ -------------------------
mkdir -p "$ARTIFACTS/H512"

for f in topology.pt w_bio_blocks.pt manifest.json summary.txt bin_widths.png \
         pmnist_cache_p28.pt perm_784.pt pmnist_cache_p16.pt pmnist_cache_p4.pt \
         pmnist_digit_grid.png pmnist_raster_examples.png \
         cortical_sign_matrix.png cortical_strength_matrix.png; do
    if [ -e "$ARTIFACTS/$f" ]; then
        mv "$ARTIFACTS/$f" "$ARTIFACTS/H512/$f"
        echo "  moved $f -> H512/"
    fi
done

# --- 3. Fix H256 pmnist symlink (now points to ../H512/) ------------------
if [ -L "$ARTIFACTS/H256/pmnist_cache_p28.pt" ]; then
    rm "$ARTIFACTS/H256/pmnist_cache_p28.pt"
fi
ln -s ../H512/pmnist_cache_p28.pt "$ARTIFACTS/H256/pmnist_cache_p28.pt"
echo "  fixed H256 pmnist symlink -> ../H512/pmnist_cache_p28.pt"

# --- 4. Launch H256 training -----------------------------------------------
mkdir -p "$NN_ROOT/runs/v2_grid_H256"

echo ""
echo "Launching H256 training grid..."
cd "$NN_ROOT"
nohup python -u scripts/train_grid_thesis.py \
    --artifacts-dir ../cortical_v2_prep/artifacts/H256 \
    --runs-root runs/v2_grid_H256 \
    --pixels-per-step 28 --epochs 200 --batch-size 64 --device cuda \
    --readout-bins L6_PC L5_PC \
    > runs/v2_grid_H256/grid_H256.log 2>&1 &

H256_PID=$!
echo "H256 bio training launched as PID $H256_PID"
echo "Log: $NN_ROOT/runs/v2_grid_H256/grid_H256.log"

# --- 5. Launch artificial C-match grid (GRU H=69, RNN H=116) ---------------
echo ""
echo "Launching artificial C-match grid (B-match against H=256 bio)..."
PYTHONPATH="$NN_ROOT/src" nohup python -u "$NN_ROOT/scripts/train_artificial_grid.py" \
    --artifacts-dir ../cortical_v2_prep/artifacts/H256 \
    --pixels-per-step 28 \
    --match B \
    --model-type gru,rnn \
    --epochs-a 150 --epochs-b 150 \
    --batch-size 64 --device cuda \
    --run-date H256 \
    > "$NN_ROOT/runs/artificial/grid_H256.log" 2>&1 &

ART_PID=$!
echo "Artificial C-match launched as PID $ART_PID"
echo "Log: $NN_ROOT/runs/artificial/grid_H256.log"

echo ""
echo "Monitor with:"
echo "  tail -f $NN_ROOT/runs/v2_grid_H256/grid_H256.log"
echo "  tail -f $NN_ROOT/runs/artificial/grid_H256.log"
