#!/usr/bin/env bash
# Build p14 p-MNIST cache in cortical_v2_prep artifacts.
# Run only after explicit confirmation.
set -euo pipefail

NN_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREP_ROOT="$NN_ROOT/../cortical_v2_prep"

if [[ -n "${PY:-}" ]]; then
  PYTHON=("$PY")
else
  PYTHON=(uv run python)
fi

if ! "${PYTHON[@]}" -c "import torchvision" 2>/dev/null; then
  echo "error: torchvision is required to build MNIST cache" >&2
  echo "  run 'uv sync --all-packages' from the repository root" >&2
  exit 1
fi

export PYTHONPATH="$PREP_ROOT/src"
cd "$PREP_ROOT"

echo "PREP_ROOT=$PREP_ROOT"
echo "PYTHON=${PYTHON[*]}"
"${PYTHON[@]}" -m cortical_v2_prep --config configs/h512_within_fixedk_pure.yaml build_mnist_cache --pixels-per-step 14

echo "Done. Expected cache: $PREP_ROOT/artifacts/H512_within_fixedk_pure/pmnist_cache_p14.pt"
