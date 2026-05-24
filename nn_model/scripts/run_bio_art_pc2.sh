#!/usr/bin/env bash
# Train + eval + report for all four artificial benchmark suites on PC2.
# Checkpoints: runs/artificial/{gru,rnn}/{A,B}/p{p}_${SUITE_DATE}/
# Suite meta:  runs/artificial/suites/p{p}_{A|B}_${SUITE_DATE}/
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

SUITE_DATE="${SUITE_DATE:-$(date +%Y%m%d)}"
DEVICE="${DEVICE:-cuda}"
PHASE="${PHASE:-train,eval,report}"

declare -A PROTOCOLS=(
  [p16_50ep]="16:A:benchmark/configs/p16_50ep.yaml"
  [p16_50ep_B]="16:B:benchmark/configs/p16_50ep_B.yaml"
  [p28_matchA]="28:A:benchmark/configs/p28_matchA.yaml"
  [p28_matchB]="28:B:benchmark/configs/p28_matchB.yaml"
)

echo "=== Preflight (SUITE_DATE=${SUITE_DATE}) ==="
python scripts/preflight_bio_art_benchmark.py --suite-date "${SUITE_DATE}"

for spec in p16_50ep p16_50ep_B p28_matchA p28_matchB; do
  IFS=: read -r P MATCH CONFIG <<< "${PROTOCOLS[$spec]}"
  OUT="runs/artificial/suites/p${P}_${MATCH}_${SUITE_DATE}"
  mkdir -p "$OUT"
  echo ""
  echo "=== ${spec} -> ${OUT} ==="
  python scripts/run_bio_art_benchmark.py \
    --protocol "${CONFIG}" \
    --suite-dir "${OUT}" \
    --phase "${PHASE}" \
    --device "${DEVICE}" \
    2>&1 | tee "${OUT}/run.log"
done

echo ""
echo "Done. Suites under runs/artificial/suites/p*_{A,B}_${SUITE_DATE}/"
echo "Checkpoints under runs/artificial/{gru,rnn}/{A,B}/p*_${SUITE_DATE}/"
