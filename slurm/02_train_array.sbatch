#!/usr/bin/env bash
#SBATCH --job-name=cortical-train
#SBATCH --partition=merit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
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

CMD_ARGS=(
  --manifest grids/thesis_suite/thesis_manifest.json
  --grid-dir runs/grids/thesis_suite
  --shard-output
  --require-cuda
)

NUM_SHARDS="${NUM_SHARDS:-0}"
if [[ "$NUM_SHARDS" -gt 0 ]]; then
  CMD_ARGS+=(--num-shards "$NUM_SHARDS" --shard-id "${SLURM_ARRAY_TASK_ID}")
  if [[ -n "${RUN_INDICES:-}" ]]; then
    # RUN_INDICES uses ':' delimiter in --export so sbatch does not split on commas.
    CMD_ARGS+=(--indices "${RUN_INDICES//:/,}")
  fi
else
  CMD_ARGS+=(--index "${SLURM_ARRAY_TASK_ID}")
fi

if [[ "${FORCE_RETRAIN:-0}" == "1" ]]; then
  CMD_ARGS+=(--force-retrain)
else
  CMD_ARGS+=(--skip-complete)
fi

"$PYTHON_BIN" -u scripts/train_grid_manifest.py "${CMD_ARGS[@]}"
