#!/usr/bin/env bash
#SBATCH --job-name=cortical-suite
#SBATCH --partition=merit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=slurm/logs/suite_%j.out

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

SKIP_PREP="${SKIP_PREP:-0}"
SKIP_POST="${SKIP_POST:-0}"
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
ALLOW_PARTIAL="${ALLOW_PARTIAL:-0}"
EXPORT_ON_PARTIAL="${EXPORT_ON_PARTIAL:-0}"

# ---------------------------------------------------------------------------
# Stage 0: Offline artifact & cache prep
# ---------------------------------------------------------------------------
if [[ "$SKIP_PREP" -eq 0 ]]; then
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
  echo "=== [Stage 0/2] Building missing prep artifacts & caches ==="
  "$PYTHON_BIN" -u scripts/run_thesis_suite.py --all --prep-only

  cd "$REPO_ROOT/cortical_v2_prep"
  "$PYTHON_BIN" -m cortical_v2_prep --config configs/h512_within_fixedk_pure.yaml verify
else
  echo "=== [Stage 0/2] Skipping prep (SKIP_PREP=1) ==="
fi

# ---------------------------------------------------------------------------
# Stage 1: Dynamic Multi-GPU Pool
# ---------------------------------------------------------------------------
cd "$REPO_ROOT/nn_model"
echo "=== [Stage 1/2] Launching dynamic multi-GPU worker pool ==="

POOL_ARGS=(
  --manifest grids/thesis_suite/thesis_manifest.json
  --grid-dir runs/grids/thesis_suite
  --log-dir "$REPO_ROOT/slurm/logs/runs_${SLURM_JOB_ID:-local}"
  --require-cuda
)
if [[ -n "${RUN_INDICES:-}" ]]; then
  POOL_ARGS+=(--indices "${RUN_INDICES//:/,}")
fi
if [[ "$FORCE_RETRAIN" == "1" ]]; then
  POOL_ARGS+=(--force-retrain)
fi

set +e
"$PYTHON_BIN" -u scripts/run_multigpu_pool.py "${POOL_ARGS[@]}" &
POOL_PID=$!
SIGNALLED=0
trap 'SIGNALLED=1; echo "[00_all_in_one] Caught TERM/INT; forwarding SIGTERM to pool pid $POOL_PID..." >&2; kill -TERM "$POOL_PID" 2>/dev/null || true' TERM INT
wait "$POOL_PID"
TRAIN_RC=$?
if [[ "$SIGNALLED" -eq 1 ]] && kill -0 "$POOL_PID" 2>/dev/null; then
  wait "$POOL_PID"
  TRAIN_RC=$?
fi
trap - TERM INT
set -e

# ---------------------------------------------------------------------------
# Stage 2: Merge shards, audit, reference diff, tables & figures
# ---------------------------------------------------------------------------
AUDIT_RC=0
if [[ "$SKIP_POST" -eq 0 ]]; then
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
  fi
  echo "=== [Stage 2/2] Post-processing (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}) ==="

  FIN_ARGS=()
  if [[ "$ALLOW_PARTIAL" == "1" ]]; then
    FIN_ARGS+=(--allow-partial)
  fi
  "$PYTHON_BIN" -u scripts/finalize_thesis_suite.py "${FIN_ARGS[@]}" || true

  set +e
  "$PYTHON_BIN" -u scripts/audit_thesis_runs.py --json runs/grids/thesis_suite/audit_report.json
  AUDIT_RC=$?
  set -e

  if [[ "$AUDIT_RC" -eq 0 || "$EXPORT_ON_PARTIAL" == "1" ]]; then
    "$PYTHON_BIN" -u scripts/compare_random_conn_ablation.py
    "$PYTHON_BIN" -u scripts/export_results_synthesis_tables.py
    "$PYTHON_BIN" -u scripts/render_h512_progress_report.py
    "$PYTHON_BIN" -u scripts/export_thesis_suite_figures.py

    if command -v pdflatex >/dev/null 2>&1; then
      (
        cd "$REPO_ROOT/nn_model/docs"
        pdflatex -interaction=nonstopmode H512_bio_art_results_synthesis.tex || echo "WARNING: pdflatex failed for H512_bio_art_results_synthesis.tex"
        pdflatex -interaction=nonstopmode H512_bio_art_results_synthesis.tex || true
        pdflatex -interaction=nonstopmode h512_progress_report.tex || echo "WARNING: pdflatex failed for h512_progress_report.tex"
        pdflatex -interaction=nonstopmode h512_progress_report.tex || true
      )
    else
      echo "pdflatex not found; skipping PDF compilation."
    fi
  else
    echo "Partial suite (audit_rc=$AUDIT_RC, ALLOW_PARTIAL=$ALLOW_PARTIAL): skipping full-suite table/figure export."
    echo "Resume missing runs with: ./slurm/submit_thesis_suite.sh --retry-missing --skip-prep"
  fi
else
  echo "=== [Stage 2/2] Skipping post-processing (SKIP_POST=1) ==="
fi

if [[ "$TRAIN_RC" -ne 0 ]]; then
  exit "$TRAIN_RC"
fi
if [[ "$SKIP_POST" -eq 0 && "$AUDIT_RC" -ne 0 && "$ALLOW_PARTIAL" != "1" ]]; then
  exit "$AUDIT_RC"
fi

echo "All-in-one suite job finished cleanly."
