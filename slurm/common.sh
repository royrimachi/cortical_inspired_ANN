#!/usr/bin/env bash
# Shared environment and diagnostics helper for Slurm jobs.

if [[ -z "${REPO_ROOT:-}" ]]; then
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/nn_model/grids/thesis_suite/thesis_manifest.json" ]]; then
    REPO_ROOT="$SLURM_SUBMIT_DIR"
  else
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  fi
fi
export REPO_ROOT

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: Python interpreter not found or not executable at: $PYTHON_BIN" >&2
  echo "Run ./slurm/setup_env.sh on the login node first (or set PYTHON_BIN)." >&2
  exit 1
fi
export PYTHON_BIN

THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export MPLBACKEND="Agg"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT/nn_model/src:$REPO_ROOT/cortical_v2_prep/src${PYTHONPATH:+:$PYTHONPATH}"

slurm_print_env() {
  echo "========================================================================"
  echo "Timestamp:          $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  echo "Host:               $(hostname)"
  echo "Repo root:          $REPO_ROOT"
  echo "Python:             $PYTHON_BIN"
  echo "SLURM_JOB_ID:       ${SLURM_JOB_ID:-none}"
  echo "SLURM_ARRAY_JOB_ID: ${SLURM_ARRAY_JOB_ID:-none}"
  echo "SLURM_ARRAY_TASK:   ${SLURM_ARRAY_TASK_ID:-none}"
  echo "SLURM_CPUS_PER_TASK:${SLURM_CPUS_PER_TASK:-unset} (threads=$THREADS)"
  echo "CUDA_VISIBLE_DEVICES:${CUDA_VISIBLE_DEVICES:-unset}"
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPUs (nvidia-smi):"
    nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv,noheader || true
  fi
  "$PYTHON_BIN" -c "import torch; print(f'PyTorch={torch.__version__} torch.cuda={torch.version.cuda} cuda_avail={torch.cuda.is_available()} count={torch.cuda.device_count()}')" || true
  echo "========================================================================"
}
