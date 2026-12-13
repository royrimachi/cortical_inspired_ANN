#!/usr/bin/env bash
# Login-node sequential wave watcher for QOS MaxSubmitPU=1, MaxJobsPU=1, MaxWall=12:00:00.
# Run inside tmux or screen on the login node to finish all 45 runs unattended across
# multiple 12h Slurm allocations without ever having >1 job queued/running at once.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/nn_model/grids/thesis_suite/thesis_manifest.json"

MAX_WAVES=6
GPUS=4
PARTITION=""
GRES=""
CPUS_PER_TASK=""
MEM=""
TRAIN_TIME=""
ACCOUNT=""
QOS=""
SKIP_PREP=0
SLEEP_SECS=15
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./slurm/watch_and_resume.sh [OPTIONS]

Run on the Slurm login node inside tmux/screen to complete all 45 thesis runs
unattended under QOS MaxSubmitPU=1, MaxJobsPU=1, MaxWall=12:00:00.
Submits 1 job at a time via `submit_thesis_suite.sh --retry-missing --wait`
until 45/45 runs are audit-complete or a wave makes zero progress.

Options:
  --max-waves <N>          Max sequential 1-job waves (default: 6)
  --gpus <N>               GPUs per wave (default: 4; e.g. 1 for merit-gpu3)
  --partition <name>       Slurm partition override
  --gres <spec>            Explicit Slurm --gres override
  --cpus-per-task <N>      CPUs per wave override
  --mem <size>             Memory per wave override
  --train-time <HH:MM:SS>  Walltime per wave (default: 12:00:00)
  --account <name>         Optional Slurm --account
  --qos <name>             Optional Slurm --qos
  --skip-prep              Skip Stage 0 prep on wave 1 (waves >=2 always skip prep)
  --sleep <seconds>        Pause between waves for Slurm accounting (default: 15)
  --dry-run                Print wave 1 planned command and exit
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-waves) MAX_WAVES="${2:?missing --max-waves value}"; shift 2 ;;
    --gpus) GPUS="${2:?missing --gpus value}"; shift 2 ;;
    --partition) PARTITION="${2:?missing --partition value}"; shift 2 ;;
    --gres) GRES="${2:?missing --gres value}"; shift 2 ;;
    --cpus-per-task) CPUS_PER_TASK="${2:?missing --cpus-per-task value}"; shift 2 ;;
    --mem) MEM="${2:?missing --mem value}"; shift 2 ;;
    --train-time) TRAIN_TIME="${2:?missing --train-time value}"; shift 2 ;;
    --account) ACCOUNT="${2:?missing --account value}"; shift 2 ;;
    --qos) QOS="${2:?missing --qos value}"; shift 2 ;;
    --skip-prep) SKIP_PREP=1; shift ;;
    --sleep) SLEEP_SECS="${2:?missing --sleep value}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if ! [[ "$MAX_WAVES" =~ ^[0-9]+$ ]] || [[ "$MAX_WAVES" -lt 1 ]]; then
  echo "ERROR: --max-waves must be a positive integer, got '$MAX_WAVES'" >&2
  exit 2
fi
if ! [[ "$SLEEP_SECS" =~ ^[0-9]+$ ]]; then
  echo "ERROR: --sleep must be a non-negative integer, got '$SLEEP_SECS'" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

TOTAL_RUNS="$("$PYTHON_BIN" -c "import json; print(len(json.load(open('$MANIFEST'))['runs']))")"

count_complete() {
  "$PYTHON_BIN" - "$REPO_ROOT" "$MANIFEST" <<'PY'
import json, sys
from pathlib import Path
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "nn_model" / "src"))
from nn_model.thesis_audit import audit_run

runs = json.load(open(sys.argv[2]))["runs"]
done = sum(
    1
    for r in runs
    if audit_run(str(r["run_id"]), root=repo / "nn_model", manifest_row=r).status == "complete"
)
print(done)
PY
}

if [[ "$DRY_RUN" -eq 0 ]] && command -v squeue >/dev/null 2>&1; then
  ACTIVE_JOBS="$(squeue -h -u "${USER:-$(whoami)}" 2>/dev/null || true)"
  if [[ -n "$ACTIVE_JOBS" ]]; then
    echo "ERROR: You already have an active/pending Slurm job in squeue (MaxSubmitPU=1):" >&2
    echo "$ACTIVE_JOBS" >&2
    echo "Wait for it to finish before starting watch_and_resume.sh." >&2
    exit 1
  fi
fi

for ((wave = 1; wave <= MAX_WAVES; wave++)); do
  before="$(count_complete)"
  echo "========================================================================"
  echo "[Wave $wave/$MAX_WAVES] $(date -u +"%Y-%m-%dT%H:%M:%SZ") | complete=$before/$TOTAL_RUNS"
  echo "========================================================================"

  if [[ "$before" -ge "$TOTAL_RUNS" ]]; then
    echo "All $TOTAL_RUNS/$TOTAL_RUNS thesis runs are audit-complete!"
    exit 0
  fi

  CMD=(
    "$REPO_ROOT/slurm/submit_thesis_suite.sh"
    --retry-missing
    --wait
    --allow-partial
    --gpus "$GPUS"
  )
  if [[ "$wave" -gt 1 || "$SKIP_PREP" -eq 1 ]]; then
    CMD+=(--skip-prep)
  fi
  [[ -n "$PARTITION" ]] && CMD+=(--partition "$PARTITION")
  [[ -n "$GRES" ]] && CMD+=(--gres "$GRES")
  [[ -n "$CPUS_PER_TASK" ]] && CMD+=(--cpus-per-task "$CPUS_PER_TASK")
  [[ -n "$MEM" ]] && CMD+=(--mem "$MEM")
  [[ -n "$TRAIN_TIME" ]] && CMD+=(--train-time "$TRAIN_TIME")
  [[ -n "$ACCOUNT" ]] && CMD+=(--account "$ACCOUNT")
  [[ -n "$QOS" ]] && CMD+=(--qos "$QOS")
  if [[ "$DRY_RUN" -eq 1 ]]; then
    CMD+=(--dry-run)
    "${CMD[@]}"
    echo ""
    echo "[dry-run] Subsequent waves would re-run --retry-missing --skip-prep until $TOTAL_RUNS/$TOTAL_RUNS complete."
    exit 0
  fi

  set +e
  "${CMD[@]}"
  WAVE_RC=$?
  set -e

  after="$(count_complete)"
  gained=$((after - before))
  echo ""
  echo "[Wave $wave/$MAX_WAVES] Finished (rc=$WAVE_RC): complete=$after/$TOTAL_RUNS (+$gained this wave)"

  if [[ "$after" -ge "$TOTAL_RUNS" ]]; then
    echo "All $TOTAL_RUNS/$TOTAL_RUNS thesis runs are audit-complete!"
    exit 0
  fi

  if [[ "$gained" -le 0 ]]; then
    echo "ERROR: Wave $wave completed 0 new runs ($after/$TOTAL_RUNS). Stopping to prevent an infinite retry loop." >&2
    echo "Inspect slurm/logs/suite_*.out and slurm/logs/runs_*/ to diagnose the failure." >&2
    exit 1
  fi

  if [[ "$wave" -lt "$MAX_WAVES" && "$SLEEP_SECS" -gt 0 ]]; then
    echo "Sleeping ${SLEEP_SECS}s before submitting wave $((wave + 1))..."
    sleep "$SLEEP_SECS"
  fi
done

final_done="$(count_complete)"
echo "ERROR: Reached --max-waves=$MAX_WAVES with $final_done/$TOTAL_RUNS complete. Re-run watch_and_resume.sh to continue." >&2
exit 1
