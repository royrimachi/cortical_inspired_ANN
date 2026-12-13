#!/usr/bin/env bash
#SBATCH --job-name=cortical-train
#SBATCH --partition=merit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-44%6
#SBATCH --output=slurm/logs/train_%A_%a.out

set -euo pipefail

if [[ -z "${REPO_ROOT:-}" ]]; then
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/slurm/common.sh" ]]; then
    REPO_ROOT="$SLURM_SUBMIT_DIR"
  else
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  fi
fi
source "$REPO_ROOT/slurm/common.sh"

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "ERROR: SLURM_ARRAY_TASK_ID is not set. Submit via sbatch --array=... or ./slurm/submit_thesis_suite.sh." >&2
  exit 2
fi

slurm_print_env

cd "$REPO_ROOT/nn_model"

EXTRA_ARGS=()
if [[ "${FORCE_RETRAIN:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--force-retrain)
else
  EXTRA_ARGS+=(--skip-complete)
fi

"$PYTHON_BIN" -u scripts/train_grid_manifest.py \
  --manifest grids/thesis_suite/thesis_manifest.json \
  --grid-dir runs/grids/thesis_suite \
  --index "${SLURM_ARRAY_TASK_ID}" \
  --shard-output \
  --require-cuda \
  "${EXTRA_ARGS[@]}"
