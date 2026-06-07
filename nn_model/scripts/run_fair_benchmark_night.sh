#!/usr/bin/env bash
# Train matched GRU+RNN and evaluate vs frozen cortical refs (150-epoch fair protocol).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

PHASE="${PHASE:-train,eval,report}"
DEVICE="${DEVICE:-cuda}"

echo "=== p16 fair benchmark ==="
python scripts/run_bio_art_benchmark.py \
  --protocol benchmark/configs/p16_fair.yaml \
  --phase "$PHASE" \
  --device "$DEVICE" 2>&1 | tee runs/benchmark/p16_fair_train.log

echo "=== p28 fair benchmark ==="
python scripts/run_bio_art_benchmark.py \
  --protocol benchmark/configs/p28_fair.yaml \
  --phase "$PHASE" \
  --device "$DEVICE" 2>&1 | tee runs/benchmark/p28_fair_train.log

echo "Done. See runs/benchmark/p16_fair_* and p28_fair_*"
