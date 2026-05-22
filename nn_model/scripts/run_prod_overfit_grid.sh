#!/usr/bin/env bash
# S1 prod overfit grid (B1, B2, B5). Run from PartI/nn_model with parti_nn active.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PARTI_TAU_M_JSON
CSV="../brain_data_extraction/data/generated/prod-run/biological_blueprint.csv"
PY="PYTHONPATH=src python -u scripts/sanity_whisker_overfit.py"

echo "=== B1: no leak, inh=1, gain=1 ==="
$PY --csv "$CSV" --output-dir runs/overfit_prod_b1 \
  --hz-low 10 --hz-high 80 --steps 200 \
  --n-per-bin-mode biological --no-leak \
  --inh-gain 1.0 --global-gain 1.0 \
  --lr 0.1 --batch-size 16 --max-steps 2000 \
  --device cuda --seed 42 --log-every 100

echo "=== B2: no leak, inh=5, gain=0.5 ==="
$PY --csv "$CSV" --output-dir runs/overfit_prod_b2 \
  --hz-low 10 --hz-high 80 --steps 200 \
  --n-per-bin-mode biological --no-leak \
  --inh-gain 5.0 --global-gain 0.5 \
  --lr 0.05 --batch-size 16 --max-steps 3000 \
  --device cuda --seed 42 --log-every 100

echo "=== B5: easier 20 vs 40 Hz, steps 500 ==="
$PY --csv "$CSV" --output-dir runs/overfit_prod_b5 \
  --hz-low 20 --hz-high 40 --steps 500 \
  --n-per-bin-mode biological --no-leak \
  --inh-gain 1.0 --global-gain 1.0 \
  --lr 0.1 --batch-size 16 --max-steps 2000 \
  --device cuda --seed 42 --log-every 100
