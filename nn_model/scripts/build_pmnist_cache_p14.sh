#!/usr/bin/env bash
# Build p14 p-MNIST cache in cortical_v2_prep artifacts.
# Run only after explicit confirmation.
set -euo pipefail

NN_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREP_ROOT="$NN_ROOT/../cortical_v2_prep"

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
if [ -z "${PY:-}" ]; then
  echo "error: set PY=..." >&2
  exit 1
fi

if ! "$PY" -c "import torchvision" 2>/dev/null; then
  echo "error: torchvision is required to build MNIST cache" >&2
  echo "  pip install torchvision  (inside your selected env)" >&2
  exit 1
fi

export PYTHONPATH="$PREP_ROOT/src"
cd "$PREP_ROOT"

echo "PREP_ROOT=$PREP_ROOT"
echo "PY=$PY"
"$PY" -m cortical_v2_prep --config configs/h512_within_fixedk_pure.yaml build_mnist_cache --pixels-per-step 14

echo "Done. Expected cache: $PREP_ROOT/artifacts/H512_within_fixedk_pure/pmnist_cache_p14.pt"
