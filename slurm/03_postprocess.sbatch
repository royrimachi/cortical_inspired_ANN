#!/usr/bin/env bash
#SBATCH --job-name=cortical-post
#SBATCH --partition=merit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/post_%j.out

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

cd "$REPO_ROOT/nn_model"

ALLOW_PARTIAL="${ALLOW_PARTIAL:-0}"
EXPORT_ON_PARTIAL="${EXPORT_ON_PARTIAL:-0}"

FIN_ARGS=()
if [[ "$ALLOW_PARTIAL" == "1" ]]; then
  FIN_ARGS+=(--allow-partial)
fi

echo "[1/6] Merging shards and comparing against committed reference tables..."
"$PYTHON_BIN" -u scripts/finalize_thesis_suite.py "${FIN_ARGS[@]}"

echo "[2/6] Running audit_thesis_runs.py..."
set +e
"$PYTHON_BIN" -u scripts/audit_thesis_runs.py --json runs/grids/thesis_suite/audit_report.json
AUDIT_RC=$?
set -e

if [[ "$AUDIT_RC" -ne 0 && "$ALLOW_PARTIAL" != "1" ]]; then
  echo "ERROR: Thesis suite audit incomplete (exit $AUDIT_RC). Re-run missing tasks with:" >&2
  echo "  ./slurm/submit_thesis_suite.sh --retry-missing --skip-prep" >&2
  exit "$AUDIT_RC"
fi

if [[ "$AUDIT_RC" -eq 0 || "$EXPORT_ON_PARTIAL" == "1" ]]; then
  echo "[3/6] Running random-connectivity ablation summary..."
  "$PYTHON_BIN" -u scripts/compare_random_conn_ablation.py

  echo "[4/6] Exporting synthesis LaTeX tables..."
  "$PYTHON_BIN" -u scripts/export_results_synthesis_tables.py

  echo "[5/6] Rendering H512 progress report tables & figures..."
  "$PYTHON_BIN" -u scripts/render_h512_progress_report.py

  echo "[6/6] Exporting thesis suite figure bundle..."
  "$PYTHON_BIN" -u scripts/export_thesis_suite_figures.py

  if command -v pdflatex >/dev/null 2>&1; then
    echo "Compiling LaTeX reports..."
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
  echo "Partial mode (ALLOW_PARTIAL=1, $AUDIT_RC != 0): skipping full-suite table/figure regeneration."
fi

echo "Post-processing finished."
