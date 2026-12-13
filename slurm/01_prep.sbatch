#!/usr/bin/env bash
#SBATCH --job-name=cortical-prep
#SBATCH --partition=merit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/prep_%j.out

set -euo pipefail

if [[ -z "${REPO_ROOT:-}" ]]; then
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/slurm/common.sh" ]]; then
    REPO_ROOT="$SLURM_SUBMIT_DIR"
  else
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  fi
fi
source "$REPO_ROOT/slurm/common.sh"

slurm_print_env

MNIST_ROOT="${CORTICAL_V2_MNIST_ROOT:-$REPO_ROOT/cortical_v2_prep/data/mnist}"
FASHION_ROOT="${CORTICAL_V2_FASHION_ROOT:-$REPO_ROOT/cortical_v2_prep/data/fashion_mnist}"

if [[ ! -d "$MNIST_ROOT/MNIST/raw" || ! -d "$FASHION_ROOT/FashionMNIST/raw" ]]; then
  echo "ERROR: Raw MNIST / Fashion-MNIST datasets not found for offline compute-node prep." >&2
  echo "  Expected: $MNIST_ROOT/MNIST/raw" >&2
  echo "  Expected: $FASHION_ROOT/FashionMNIST/raw" >&2
  echo "Run ./slurm/setup_env.sh on the login node first." >&2
  exit 2
fi

cd "$REPO_ROOT/nn_model"
echo "Building missing cortical_v2_prep artifacts & p-MNIST / Fashion-MNIST caches..."
"$PYTHON_BIN" -u scripts/run_thesis_suite.py --all --prep-only

cd "$REPO_ROOT/cortical_v2_prep"
echo "Verifying H512_within_fixedk_pure artifacts..."
"$PYTHON_BIN" -m cortical_v2_prep --config configs/h512_within_fixedk_pure.yaml verify

echo "Prep stage completed successfully."
