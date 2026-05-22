#!/usr/bin/env bash
# Phase C: full training after S1 passes (B2-like dynamics). Run from PartI/nn_model.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PARTI_TAU_M_JSON
CSV="../brain_data_extraction/data/generated/prod-run/biological_blueprint.csv"
COMMON=(
  --csv "$CSV"
  --n-per-bin-mode biological
  --no-leak
  --inh-gain 5.0
  --global-gain 0.5
  --hz-low 20
  --hz-high 40
  --steps 200
  --batches-per-epoch 64
  --stage1-epochs 15
  --stage2-epochs 30
  --early-stop-patience 0
  --readout-pool mean_full
  --psychometric
  --seed 42
)

echo "=== Bio ==="
PYTHONPATH=src python -u scripts/train_challenge_whisker_frequency.py \
  "${COMMON[@]}" --output-dir runs/whisker_bio_v3

echo "=== Shuffle ==="
PYTHONPATH=src python -u scripts/train_challenge_whisker_frequency.py \
  "${COMMON[@]}" --shuffle --output-dir runs/whisker_shuffle_v3
