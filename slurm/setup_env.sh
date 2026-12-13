#!/usr/bin/env bash
# One-time login-node setup for the merit Slurm cluster (requires internet).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_TESTS=0
SKIP_DOWNLOAD=0

usage() {
  cat <<'EOF'
Usage: ./slurm/setup_env.sh [OPTIONS]

Run on the Slurm login node (with internet access) before submitting jobs:
  1. Syncs the uv workspace (.venv) with Linux CUDA 12.6 PyTorch wheels
  2. Pre-downloads raw MNIST & Fashion-MNIST so compute nodes can run offline
  3. Runs fast nn_model unit tests

Options:
  --skip-download   Do not download MNIST / Fashion-MNIST raw files
  --skip-tests      Skip pytest sanity check
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' is not installed or not on PATH." >&2
  echo "Install it on the login node with:" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

cd "$REPO_ROOT"
echo "[1/3] Syncing uv workspace packages..."
uv sync --all-packages

PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
"$PYTHON_BIN" -c "import sys, torch, torchvision; print(f'platform={sys.platform} torch={torch.__version__} torchvision={torchvision.__version__} torch.cuda={torch.version.cuda} mps_avail={torch.backends.mps.is_available()}')"

if [[ "$SKIP_DOWNLOAD" -eq 0 ]]; then
  echo "[2/3] Pre-downloading raw MNIST and Fashion-MNIST datasets..."
  MNIST_ROOT="${CORTICAL_V2_MNIST_ROOT:-$REPO_ROOT/cortical_v2_prep/data/mnist}"
  FASHION_ROOT="${CORTICAL_V2_FASHION_ROOT:-$REPO_ROOT/cortical_v2_prep/data/fashion_mnist}"
  mkdir -p "$MNIST_ROOT" "$FASHION_ROOT"
  "$PYTHON_BIN" - "$MNIST_ROOT" "$FASHION_ROOT" <<'PY'
import sys
from torchvision import datasets

mnist_root, fashion_root = sys.argv[1], sys.argv[2]
datasets.MNIST(root=mnist_root, train=True, download=True)
datasets.MNIST(root=mnist_root, train=False, download=True)
datasets.FashionMNIST(root=fashion_root, train=True, download=True)
datasets.FashionMNIST(root=fashion_root, train=False, download=True)
print(f"Downloaded MNIST -> {mnist_root}")
print(f"Downloaded Fashion-MNIST -> {fashion_root}")
PY
else
  echo "[2/3] Skipping dataset download (--skip-download)."
fi

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  echo "[3/3] Running fast nn_model unit tests..."
  (cd "$REPO_ROOT/nn_model" && "$REPO_ROOT/.venv/bin/pytest" tests -q -m "not slow")
else
  echo "[3/3] Skipping tests (--skip-tests)."
fi

echo ""
echo "Setup complete. Recommended next commands:"
echo "  ./slurm/submit_thesis_suite.sh --smoke   # 1-run GPU smoke test"
echo "  ./slurm/submit_thesis_suite.sh           # full 45-run thesis suite"
