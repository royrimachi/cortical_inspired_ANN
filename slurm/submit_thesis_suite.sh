#!/usr/bin/env bash
# Orchestrate the H512 thesis suite on Slurm.
# Default: single all-in-one multi-GPU job (respects QOS MaxSubmitPU=1, MaxJobsPU=1, MaxWall=12:00:00).
# Optional: --multi-job for clusters with higher MaxSubmitPU limits.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/nn_model/grids/thesis_suite/thesis_manifest.json"

PARTITION="merit"
GPUS=""
GRES=""
CPUS_PER_TASK=""
MEM=""
TRAIN_TIME=""
MULTI_JOB=0
SHARDS=4
PER_RUN=0
MAX_CONCURRENT=6
ACCOUNT=""
QOS=""

MODE="all"
GROUP_ARG=""
INDICES_ARG=""
SKIP_PREP=0
SKIP_POST=0
FORCE_RETRAIN=0
ALLOW_PARTIAL=0
WAIT_FOR_JOB=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./slurm/submit_thesis_suite.sh [OPTIONS]

Submit the H512 thesis reproduction pipeline on Slurm.
By default, runs as 1 single Slurm job (slurm/00_all_in_one.sbatch) using a dynamic
multi-GPU worker pool, compatible with QOS MaxSubmitPU=1, MaxJobsPU=1, MaxWall=12:00:00.

Selection modes:
  --smoke                  Run 1 canonical baseline (index 17) on 1 GPU (time: 01:00:00)
  --group <names>          Comma-separated groups (final,fashion,trainaug,random_conn,variants,elman_pc)
  --indices <spec>         Explicit manifest indices/ranges (e.g. 0-13 or 17,34)
  --retry-missing          Audit runs and submit only pending/untrusted manifest indices

Resource & Slurm overrides:
  --gpus <N>               GPUs for single-job mode (default: 4 for suite, 1 for --smoke; clamped to run count)
  --partition <name>       Slurm partition (default: merit)
  --gres <spec>            Explicit Slurm --gres (overrides --gpus, e.g. gpu:RTX5000:4)
  --cpus-per-task <N>      CPUs per job (default: max(4, gpus*2) single-job; 2 multi-job)
  --mem <size>             Memory per job (default: 24G for >=2 GPUs, 16G for 1 GPU)
  --train-time <HH:MM:SS>  Walltime (default: 12:00:00 single-job, 01:00:00 --smoke, 06:00:00 multi-job)
  --account <name>         Optional Slurm --account
  --qos <name>             Optional Slurm --qos

Multi-job mode (only for clusters allowing MaxSubmitPU > 1):
  --multi-job              Chain 01_prep -> 02_train_array -> 03_postprocess
  --shards <N>             With --multi-job: pack runs into N GPU shards (default: 4)
  --per-run                With --multi-job: submit 1 array task per run
  --max-concurrent <N>     With --multi-job: max simultaneous array tasks (default: 6)

Workflow controls:
  --skip-prep              Skip Stage 0 prep & cache verification
  --skip-post              Skip Stage 2 audit, tables & figure exports
  --force-retrain          Retrain even audit-complete runs
  --allow-partial          Pass ALLOW_PARTIAL=1 to post-processing
  --wait                   Block until the submitted single job finishes (passes sbatch --wait)
  --dry-run                Print sbatch command(s) without submitting
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) MODE="smoke"; shift ;;
    --group) MODE="group"; GROUP_ARG="${2:?missing --group value}"; shift 2 ;;
    --indices) MODE="indices"; INDICES_ARG="${2:?missing --indices value}"; shift 2 ;;
    --retry-missing) MODE="retry"; shift ;;
    --gpus) GPUS="${2:?missing --gpus value}"; shift 2 ;;
    --partition) PARTITION="${2:?missing --partition value}"; shift 2 ;;
    --gres) GRES="${2:?missing --gres value}"; shift 2 ;;
    --cpus-per-task) CPUS_PER_TASK="${2:?missing --cpus-per-task value}"; shift 2 ;;
    --mem) MEM="${2:?missing --mem value}"; shift 2 ;;
    --train-time) TRAIN_TIME="${2:?missing --train-time value}"; shift 2 ;;
    --multi-job) MULTI_JOB=1; shift ;;
    --shards) SHARDS="${2:?missing --shards value}"; shift 2 ;;
    --per-run) PER_RUN=1; shift ;;
    --max-concurrent) MAX_CONCURRENT="${2:?missing --max-concurrent value}"; shift 2 ;;
    --account) ACCOUNT="${2:?missing --account value}"; shift 2 ;;
    --qos) QOS="${2:?missing --qos value}"; shift 2 ;;
    --skip-prep) SKIP_PREP=1; shift ;;
    --skip-post) SKIP_POST=1; shift ;;
    --force-retrain) FORCE_RETRAIN=1; shift ;;
    --allow-partial) ALLOW_PARTIAL=1; shift ;;
    --wait) WAIT_FOR_JOB=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -n "$GPUS" ]] && { ! [[ "$GPUS" =~ ^[0-9]+$ ]] || [[ "$GPUS" -lt 1 ]]; }; then
  echo "ERROR: --gpus must be a positive integer, got '$GPUS'" >&2
  exit 2
fi
if ! [[ "$SHARDS" =~ ^[0-9]+$ ]] || [[ "$SHARDS" -lt 1 ]]; then
  echo "ERROR: --shards must be a positive integer, got '$SHARDS'" >&2
  exit 2
fi
if [[ "$WAIT_FOR_JOB" -eq 1 && "$MULTI_JOB" -eq 1 ]]; then
  echo "ERROR: --wait is only supported in single-job mode (without --multi-job)" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

if [[ "$DRY_RUN" -eq 0 ]] && ! command -v sbatch >/dev/null 2>&1; then
  echo "ERROR: 'sbatch' command not found. Run this on the Slurm login node (or pass --dry-run locally)." >&2
  exit 1
fi

mkdir -p "$REPO_ROOT/slurm/logs"

TOTAL_RUNS="$("$PYTHON_BIN" -c "import json; print(len(json.load(open('$MANIFEST'))['runs']))")"
SELECTED_COLONS=""
NUM_SELECTED=0

case "$MODE" in
  all)
    SELECTED_COLONS="$("$PYTHON_BIN" -c "print(':'.join(str(i) for i in range($TOTAL_RUNS)))")"
    NUM_SELECTED="$TOTAL_RUNS"
    ;;
  smoke)
    SELECTED_COLONS="$("$PYTHON_BIN" - "$MANIFEST" <<'PY'
import json, sys
runs = json.load(open(sys.argv[1]))["runs"]
target = "gru_bio_H512_p28_fixedk_pure_builtin_baseline"
for i, r in enumerate(runs):
    if r["run_id"] == target:
        print(i)
        raise SystemExit(0)
raise SystemExit(f"smoke run not found: {target}")
PY
)"
    NUM_SELECTED=1
    ALLOW_PARTIAL=1
    ;;
  group)
    SELECTED_COLONS="$("$PYTHON_BIN" - "$MANIFEST" "$GROUP_ARG" <<'PY'
import json, sys
runs = json.load(open(sys.argv[1]))["runs"]
wanted = {g.strip() for g in sys.argv[2].split(",") if g.strip()}
idxs = [str(i) for i, r in enumerate(runs) if str(r.get("group", "")) in wanted]
if not idxs:
    raise SystemExit(f"ERROR: no manifest runs matched groups={sorted(wanted)}")
print(":".join(idxs))
PY
)"
    NUM_SELECTED="$("$PYTHON_BIN" -c "print(len('$SELECTED_COLONS'.split(':')))")"
    ALLOW_PARTIAL=1
    ;;
  indices)
    SELECTED_COLONS="$("$PYTHON_BIN" - "$INDICES_ARG" "$TOTAL_RUNS" <<'PY'
import sys
spec, max_len = sys.argv[1], int(sys.argv[2])
out, seen = [], set()
for raw in spec.split(","):
    part = raw.strip()
    if not part:
        continue
    if "-" in part:
        a, b = part.split("-", 1)
        seq = range(int(a.strip()), int(b.strip()) + 1)
    else:
        seq = (int(part),)
    for idx in seq:
        if idx < 0 or idx >= max_len:
            raise SystemExit(f"ERROR: index {idx} out of range [0, {max_len - 1}]")
        if idx not in seen:
            seen.add(idx)
            out.append(str(idx))
if not out:
    raise SystemExit("ERROR: --indices resolved to empty set")
print(":".join(out))
PY
)"
    NUM_SELECTED="$("$PYTHON_BIN" -c "print(len('$SELECTED_COLONS'.split(':')))")"
    ;;
  retry)
    SELECTED_COLONS="$("$PYTHON_BIN" - "$REPO_ROOT" "$MANIFEST" <<'PY'
import json, sys
from pathlib import Path
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "nn_model" / "src"))
from nn_model.thesis_audit import audit_run

runs = json.load(open(sys.argv[2]))["runs"]
missing = []
for i, r in enumerate(runs):
    a = audit_run(str(r["run_id"]), root=repo / "nn_model", manifest_row=r)
    if a.status != "complete":
        missing.append(str(i))
print(":".join(missing))
PY
)"
    if [[ -z "$SELECTED_COLONS" ]]; then
      echo "All manifest runs are already audit-complete ($TOTAL_RUNS/$TOTAL_RUNS). Nothing to retry."
      exit 0
    fi
    NUM_SELECTED="$("$PYTHON_BIN" -c "print(len('$SELECTED_COLONS'.split(':')))")"
    ;;
esac

RUN_INDICES_EXPORT=""
if [[ "$NUM_SELECTED" -ne "$TOTAL_RUNS" ]]; then
  RUN_INDICES_EXPORT="$SELECTED_COLONS"
fi

submit_sbatch() {
  local __var_name="$1"
  local label="$2"
  shift 2
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run][$label] sbatch $*" >&2
    printf -v "$__var_name" '%s' "<${label}_JOB_ID>"
    return 0
  fi

  local raw rc=0
  set +e
  raw="$(cd "$REPO_ROOT" && sbatch --parsable "$@" 2>&1)"
  rc=$?
  set -e

  local job_id="${raw%%;*}"
  job_id="${job_id//[[:space:]]/}"

  if [[ "$rc" -ne 0 ]]; then
    if [[ "$WAIT_FOR_JOB" -eq 1 && -n "$job_id" && "$job_id" =~ ^[0-9]+$ ]]; then
      echo "Job $job_id finished with exit code $rc." >&2
      printf -v "$__var_name" '%s' "$job_id"
      return "$rc"
    fi
    echo "ERROR: sbatch failed for $label (exit $rc):" >&2
    echo "$raw" >&2
    if [[ "$raw" == *"QOSMaxSubmitJobPerUserLimit"* || "$raw" == *"QOSMaxJobsPerUserLimit"* ]]; then
      echo "" >&2
      echo "Hint: Your QOS limits active/submitted jobs (check: sacctmgr show qos format=Name,MaxSubmitPU,MaxJobsPU,MaxWall)." >&2
      echo "  Wait for your current job to finish (squeue -u \$USER), or use default single-job mode (without --multi-job)." >&2
    elif [[ "$raw" == *"QOSMaxGRESPerUser"* || "$raw" == *"MaxTRES"* || "$raw" == *"Requested node configuration is not available"* ]]; then
      echo "" >&2
      echo "Hint: Try requesting fewer GPUs (for example, --gpus 2 or --gpus 1)." >&2
    elif [[ "$raw" == *"QOSMaxWallDurationPerJobLimit"* || "$raw" == *"TimeLimit"* ]]; then
      echo "" >&2
      echo "Hint: Adjust walltime with --train-time HH:MM:SS." >&2
    fi
    exit "$rc"
  fi

  if [[ -z "$job_id" || ! "$job_id" =~ ^[0-9]+$ ]]; then
    echo "ERROR: Unexpected sbatch output for $label: $raw" >&2
    exit 1
  fi
  echo "Submitted $label job: $job_id" >&2
  printf -v "$__var_name" '%s' "$job_id"
}

if [[ "$MULTI_JOB" -eq 0 ]]; then
  # -------------------------------------------------------------------------
  # Default: Single all-in-one multi-GPU Slurm job
  # -------------------------------------------------------------------------
  if [[ -z "$GPUS" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
      REQ_GPUS=1
    else
      REQ_GPUS=4
    fi
  else
    REQ_GPUS="$GPUS"
  fi

  if [[ "$REQ_GPUS" -gt "$NUM_SELECTED" ]]; then
    EFFECTIVE_GPUS="$NUM_SELECTED"
  else
    EFFECTIVE_GPUS="$REQ_GPUS"
  fi

  if [[ -z "$GRES" ]]; then
    GRES="gpu:${EFFECTIVE_GPUS}"
  fi
  if [[ -z "$CPUS_PER_TASK" ]]; then
    CPUS_PER_TASK=$(( EFFECTIVE_GPUS * 2 ))
    if [[ "$CPUS_PER_TASK" -lt 4 ]]; then
      CPUS_PER_TASK=4
    fi
    if [[ "$CPUS_PER_TASK" -gt 16 ]]; then
      CPUS_PER_TASK=16
    fi
  fi
  if [[ -z "$MEM" ]]; then
    if [[ "$EFFECTIVE_GPUS" -ge 2 ]]; then
      MEM="24G"
    else
      MEM="16G"
    fi
  fi
  if [[ -z "$TRAIN_TIME" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
      TRAIN_TIME="01:00:00"
    else
      TRAIN_TIME="12:00:00"
    fi
  fi

  echo "Selected mode:        $MODE ($NUM_SELECTED/$TOTAL_RUNS runs)"
  echo "Execution strategy:   single all-in-one job (dynamic $EFFECTIVE_GPUS-GPU pool)"
  echo "Partition / GRES:     $PARTITION / $GRES"
  echo "CPUs / Mem / Time:    $CPUS_PER_TASK / $MEM / $TRAIN_TIME"
  echo "Skip prep / post:     $SKIP_PREP / $SKIP_POST"
  echo "Force retrain:        $FORCE_RETRAIN"
  echo "Allow partial post:   $ALLOW_PARTIAL"
  echo "Wait for completion:  $WAIT_FOR_JOB"
  echo ""

  SUITE_EXPORT="ALL,REPO_ROOT=$REPO_ROOT,SKIP_PREP=$SKIP_PREP,SKIP_POST=$SKIP_POST,FORCE_RETRAIN=$FORCE_RETRAIN,ALLOW_PARTIAL=$ALLOW_PARTIAL"
  if [[ -n "$RUN_INDICES_EXPORT" ]]; then
    SUITE_EXPORT="${SUITE_EXPORT},RUN_INDICES=$RUN_INDICES_EXPORT"
  fi

  SUITE_ARGS=(
    --partition="$PARTITION"
    --gres="$GRES"
    --cpus-per-task="$CPUS_PER_TASK"
    --mem="$MEM"
    --time="$TRAIN_TIME"
    --export="$SUITE_EXPORT"
  )
  if [[ "$WAIT_FOR_JOB" -eq 1 ]]; then
    SUITE_ARGS+=(--wait)
  fi
  if [[ -n "$ACCOUNT" ]]; then
    SUITE_ARGS+=(--account="$ACCOUNT")
  fi
  if [[ -n "$QOS" ]]; then
    SUITE_ARGS+=(--qos="$QOS")
  fi

  SUITE_JOB_ID=""
  SUITE_RC=0
  set +e
  submit_sbatch SUITE_JOB_ID "SUITE" "${SUITE_ARGS[@]}" "$REPO_ROOT/slurm/00_all_in_one.sbatch"
  SUITE_RC=$?
  set -e

  echo ""
  echo "Summary (1 Slurm job submitted):"
  echo "  Suite job:    $SUITE_JOB_ID"
  echo "  Main log:     slurm/logs/suite_${SUITE_JOB_ID}.out"
  echo "  Per-run logs: slurm/logs/runs_${SUITE_JOB_ID}/"
  echo ""
  echo "Monitor with:"
  echo "  squeue -u \$USER"
  echo "  tail -f slurm/logs/suite_${SUITE_JOB_ID}.out"
  exit "$SUITE_RC"
fi

# ---------------------------------------------------------------------------
# Optional multi-job chained mode (requires QOS MaxSubmitPU > 1)
# ---------------------------------------------------------------------------
GRES="${GRES:-gpu:1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-2}"
MEM="${MEM:-16G}"
TRAIN_TIME="${TRAIN_TIME:-06:00:00}"

NUM_SHARDS=0
if [[ "$MODE" == "smoke" || "$PER_RUN" -eq 1 ]]; then
  NUM_SHARDS=0
  if [[ "$MODE" == "smoke" ]]; then
    ARRAY_SPEC="$SELECTED_COLONS"
  elif [[ "$MODE" == "all" ]]; then
    ARRAY_SPEC="0-$((TOTAL_RUNS - 1))%${MAX_CONCURRENT}"
  else
    ARRAY_SPEC="${SELECTED_COLONS//:/,}%${MAX_CONCURRENT}"
  fi
else
  if [[ "$SHARDS" -lt "$NUM_SELECTED" ]]; then
    NUM_SHARDS="$SHARDS"
  else
    NUM_SHARDS="$NUM_SELECTED"
  fi
  if [[ "$NUM_SHARDS" -eq 1 ]]; then
    ARRAY_SPEC="0"
  else
    ARRAY_SPEC="0-$((NUM_SHARDS - 1))%${MAX_CONCURRENT}"
  fi
fi

COMMON_SBATCH=(--partition="$PARTITION" --mem="$MEM")
if [[ -n "$ACCOUNT" ]]; then
  COMMON_SBATCH+=(--account="$ACCOUNT")
fi
if [[ -n "$QOS" ]]; then
  COMMON_SBATCH+=(--qos="$QOS")
fi

echo "Selected mode:        $MODE ($NUM_SELECTED/$TOTAL_RUNS runs)"
if [[ "$NUM_SHARDS" -gt 0 ]]; then
  echo "Execution strategy:   multi-job ($NUM_SHARDS GPU shards, array: $ARRAY_SPEC)"
else
  echo "Execution strategy:   multi-job per-run array ($ARRAY_SPEC)"
fi
echo "Partition / GRES:     $PARTITION / $GRES"
echo "CPUs / Mem / Time:    $CPUS_PER_TASK / $MEM / $TRAIN_TIME"
echo "Skip prep / post:     $SKIP_PREP / $SKIP_POST"
echo "Force retrain:        $FORCE_RETRAIN"
echo "Allow partial post:   $ALLOW_PARTIAL"
echo ""

PREP_JOB_ID=""
if [[ "$SKIP_PREP" -eq 0 ]]; then
  submit_sbatch PREP_JOB_ID "PREP" \
    "${COMMON_SBATCH[@]}" \
    --export="ALL,REPO_ROOT=$REPO_ROOT" \
    "$REPO_ROOT/slurm/01_prep.sbatch"
fi

TRAIN_EXPORT="ALL,REPO_ROOT=$REPO_ROOT,FORCE_RETRAIN=$FORCE_RETRAIN,NUM_SHARDS=$NUM_SHARDS"
if [[ -n "$RUN_INDICES_EXPORT" ]]; then
  TRAIN_EXPORT="${TRAIN_EXPORT},RUN_INDICES=$RUN_INDICES_EXPORT"
fi

TRAIN_ARGS=(
  "${COMMON_SBATCH[@]}"
  --gres="$GRES"
  --cpus-per-task="$CPUS_PER_TASK"
  --time="$TRAIN_TIME"
  --array="$ARRAY_SPEC"
  --export="$TRAIN_EXPORT"
)
if [[ -n "$PREP_JOB_ID" ]]; then
  TRAIN_ARGS+=(--dependency="afterok:$PREP_JOB_ID")
fi
TRAIN_JOB_ID=""
submit_sbatch TRAIN_JOB_ID "TRAIN" "${TRAIN_ARGS[@]}" "$REPO_ROOT/slurm/02_train_array.sbatch"

POST_JOB_ID=""
if [[ "$SKIP_POST" -eq 0 ]]; then
  submit_sbatch POST_JOB_ID "POST" \
    "${COMMON_SBATCH[@]}" \
    --gres="$GRES" \
    --dependency="afterany:$TRAIN_JOB_ID" \
    --export="ALL,REPO_ROOT=$REPO_ROOT,ALLOW_PARTIAL=$ALLOW_PARTIAL" \
    "$REPO_ROOT/slurm/03_postprocess.sbatch"
fi

echo ""
echo "Summary:"
[[ -n "$PREP_JOB_ID" ]] && echo "  Prep:  $PREP_JOB_ID (slurm/logs/prep_${PREP_JOB_ID}.out)"
echo "  Train: $TRAIN_JOB_ID (slurm/logs/train_${TRAIN_JOB_ID}_<shard_or_idx>.out)"
[[ -n "$POST_JOB_ID" ]] && echo "  Post:  $POST_JOB_ID (slurm/logs/post_${POST_JOB_ID}.out)"
echo ""
echo "Monitor with: squeue -u \$USER"
