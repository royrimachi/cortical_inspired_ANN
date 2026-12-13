#!/usr/bin/env bash
# Orchestrate Prep -> GPU Array Training -> Post-Audit/Export on Slurm.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/nn_model/grids/thesis_suite/thesis_manifest.json"

PARTITION="merit"
GRES="gpu:1"
CPUS_PER_TASK=2
MEM="16G"
TRAIN_TIME="06:00:00"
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
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./slurm/submit_thesis_suite.sh [OPTIONS]

Submit the 3-stage H512 thesis reproduction pipeline on Slurm:
  Stage 0: slurm/01_prep.sbatch          (CPU prep & cache verification)
  Stage 1: slurm/02_train_array.sbatch   (1 GPU per task, up to 45 runs)
  Stage 2: slurm/03_postprocess.sbatch   (merge shards, audit, diff, tables & figures)

Selection modes (default: all 45 runs, array 0-44%6):
  --smoke                  Run 1 canonical baseline (index 17) with ALLOW_PARTIAL=1
  --group <names>          Comma-separated groups (final,fashion,trainaug,random_conn,variants,elman_pc)
  --indices <spec>         Explicit Slurm array spec (e.g. 0-13 or 17,34)
  --retry-missing          Audit runs and submit only pending/untrusted manifest indices

Slurm overrides:
  --partition <name>       Slurm partition (default: merit)
  --gres <spec>            GPU GRES for training & post (default: gpu:1)
  --max-concurrent <N>     Max simultaneous array tasks (default: 6)
  --cpus-per-task <N>      CPUs per array task (default: 2)
  --mem <size>             Memory per job (default: 16G)
  --train-time <HH:MM:SS>  Walltime per array task (default: 06:00:00)
  --account <name>         Optional Slurm --account
  --qos <name>             Optional Slurm --qos

Workflow controls:
  --skip-prep              Skip Stage 0 (01_prep.sbatch)
  --skip-post              Skip Stage 2 (03_postprocess.sbatch)
  --force-retrain          Pass --force-retrain to train_grid_manifest.py
  --allow-partial          Pass ALLOW_PARTIAL=1 to Stage 2
  --dry-run                Print sbatch commands without submitting
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) MODE="smoke"; shift ;;
    --group) MODE="group"; GROUP_ARG="${2:?missing --group value}"; shift 2 ;;
    --indices) MODE="indices"; INDICES_ARG="${2:?missing --indices value}"; shift 2 ;;
    --retry-missing) MODE="retry"; shift ;;
    --partition) PARTITION="${2:?missing --partition value}"; shift 2 ;;
    --gres) GRES="${2:?missing --gres value}"; shift 2 ;;
    --max-concurrent) MAX_CONCURRENT="${2:?missing --max-concurrent value}"; shift 2 ;;
    --cpus-per-task) CPUS_PER_TASK="${2:?missing --cpus-per-task value}"; shift 2 ;;
    --mem) MEM="${2:?missing --mem value}"; shift 2 ;;
    --train-time) TRAIN_TIME="${2:?missing --train-time value}"; shift 2 ;;
    --account) ACCOUNT="${2:?missing --account value}"; shift 2 ;;
    --qos) QOS="${2:?missing --qos value}"; shift 2 ;;
    --skip-prep) SKIP_PREP=1; shift ;;
    --skip-post) SKIP_POST=1; shift ;;
    --force-retrain) FORCE_RETRAIN=1; shift ;;
    --allow-partial) ALLOW_PARTIAL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

if [[ "$DRY_RUN" -eq 0 ]] && ! command -v sbatch >/dev/null 2>&1; then
  echo "ERROR: 'sbatch' command not found. Run this on the Slurm login node (or pass --dry-run locally)." >&2
  exit 1
fi

mkdir -p "$REPO_ROOT/slurm/logs"

RAW_ARRAY_SPEC=""
case "$MODE" in
  all)
    TOTAL_RUNS="$("$PYTHON_BIN" -c "import json; print(len(json.load(open('$MANIFEST'))['runs']))")"
    RAW_ARRAY_SPEC="0-$((TOTAL_RUNS - 1))"
    ;;
  smoke)
    RAW_ARRAY_SPEC="$("$PYTHON_BIN" - "$MANIFEST" <<'PY'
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
    ALLOW_PARTIAL=1
    ;;
  group)
    RAW_ARRAY_SPEC="$("$PYTHON_BIN" - "$MANIFEST" "$GROUP_ARG" <<'PY'
import json, sys
runs = json.load(open(sys.argv[1]))["runs"]
wanted = {g.strip() for g in sys.argv[2].split(",") if g.strip()}
idxs = [str(i) for i, r in enumerate(runs) if str(r.get("group", "")) in wanted]
if not idxs:
    raise SystemExit(f"ERROR: no manifest runs matched groups={sorted(wanted)}")
print(",".join(idxs))
PY
)"
    ALLOW_PARTIAL=1
    ;;
  indices)
    RAW_ARRAY_SPEC="$INDICES_ARG"
    ;;
  retry)
    RAW_ARRAY_SPEC="$("$PYTHON_BIN" - "$REPO_ROOT" "$MANIFEST" <<'PY'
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
print(",".join(missing))
PY
)"
    if [[ -z "$RAW_ARRAY_SPEC" ]]; then
      echo "All manifest runs are already audit-complete (45/45). Nothing to retry."
      exit 0
    fi
    ;;
esac

if [[ "$RAW_ARRAY_SPEC" == *"%"* ]]; then
  ARRAY_SPEC="$RAW_ARRAY_SPEC"
else
  ARRAY_SPEC="${RAW_ARRAY_SPEC}%${MAX_CONCURRENT}"
fi

COMMON_SBATCH=(--partition="$PARTITION" --mem="$MEM")
if [[ -n "$ACCOUNT" ]]; then
  COMMON_SBATCH+=(--account="$ACCOUNT")
fi
if [[ -n "$QOS" ]]; then
  COMMON_SBATCH+=(--qos="$QOS")
fi

echo "Selected mode:        $MODE"
echo "Array spec:           $ARRAY_SPEC"
echo "Partition / GRES:     $PARTITION / $GRES"
echo "CPUs / Mem / Time:    $CPUS_PER_TASK / $MEM / $TRAIN_TIME"
echo "Skip prep / post:     $SKIP_PREP / $SKIP_POST"
echo "Force retrain:        $FORCE_RETRAIN"
echo "Allow partial post:   $ALLOW_PARTIAL"
echo ""

run_sbatch() {
  local label="$1"
  shift
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run][$label] sbatch $*" >&2
    echo "<${label}_JOB_ID>"
  else
    local out
    out="$(cd "$REPO_ROOT" && sbatch --parsable "$@")"
    echo "Submitted $label job: $out" >&2
    echo "$out"
  fi
}

PREP_JOB_ID=""
if [[ "$SKIP_PREP" -eq 0 ]]; then
  PREP_JOB_ID="$(run_sbatch "PREP" \
    "${COMMON_SBATCH[@]}" \
    --export="ALL,REPO_ROOT=$REPO_ROOT" \
    "$REPO_ROOT/slurm/01_prep.sbatch")"
fi

TRAIN_ARGS=(
  "${COMMON_SBATCH[@]}"
  --gres="$GRES"
  --cpus-per-task="$CPUS_PER_TASK"
  --time="$TRAIN_TIME"
  --array="$ARRAY_SPEC"
  --export="ALL,REPO_ROOT=$REPO_ROOT,FORCE_RETRAIN=$FORCE_RETRAIN"
)
if [[ -n "$PREP_JOB_ID" ]]; then
  TRAIN_ARGS+=(--dependency="afterok:$PREP_JOB_ID")
fi
TRAIN_JOB_ID="$(run_sbatch "TRAIN" "${TRAIN_ARGS[@]}" "$REPO_ROOT/slurm/02_train_array.sbatch")"

POST_JOB_ID=""
if [[ "$SKIP_POST" -eq 0 ]]; then
  POST_JOB_ID="$(run_sbatch "POST" \
    "${COMMON_SBATCH[@]}" \
    --gres="$GRES" \
    --dependency="afterany:$TRAIN_JOB_ID" \
    --export="ALL,REPO_ROOT=$REPO_ROOT,ALLOW_PARTIAL=$ALLOW_PARTIAL" \
    "$REPO_ROOT/slurm/03_postprocess.sbatch")"
fi

echo ""
echo "Summary:"
[[ -n "$PREP_JOB_ID" ]] && echo "  Prep:  $PREP_JOB_ID (slurm/logs/prep_${PREP_JOB_ID}.out)"
echo "  Train: $TRAIN_JOB_ID (slurm/logs/train_${TRAIN_JOB_ID}_<idx>.out)"
[[ -n "$POST_JOB_ID" ]] && echo "  Post:  $POST_JOB_ID (slurm/logs/post_${POST_JOB_ID}.out)"
echo ""
echo "Monitor with: squeue -u \$USER"
