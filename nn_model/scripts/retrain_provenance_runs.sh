#!/usr/bin/env bash
# Retrain thesis H512 runs that fail strict provenance audit (cache paths, stale hosts, etc.).
# Safe to interrupt; re-run to continue. Does NOT use --skip-complete.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-$HOME/miniconda3/envs/parti_nn/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi

GRID_DIR="$ROOT/runs/grids/retrain_provenance"
LOG="$GRID_DIR/train.log"
mkdir -p "$GRID_DIR"

echo "Regenerating thesis manifest (45 runs incl. no-Dale + shared W_eff) ..."
"$PY" grids/thesis_suite/build_thesis_manifest.py

ONLY="$("$PY" scripts/list_provenance_retrain_ids.py --comma)"
if [[ -z "$ONLY" ]]; then
  # Runs may already be archived under runs/invalid/ — use manifest pending_train.
  ONLY="$("$PY" -c "
import json
from pathlib import Path
m = json.loads(Path('grids/thesis_suite/thesis_manifest.json').read_text())
pending = m.get('discovery', {}).get('pending_train', [])
print(','.join(pending))
")"
fi
COUNT="$(echo "$ONLY" | tr ',' '\n' | grep -c . || true)"
echo "Retraining $COUNT run(s) with --force-retrain"
echo "Log: $LOG"

if [[ -z "$ONLY" ]]; then
  echo "No runs to train (nothing pending in manifest)."
  exit 0
fi

# Optional: build caches/artifacts if missing
# "$PY" scripts/run_thesis_suite.py --build-artifacts --no-preflight

"$PY" scripts/train_grid_manifest.py \
  --manifest grids/thesis_suite/thesis_manifest.json \
  --grid-dir "$GRID_DIR" \
  --only "$ONLY" \
  --force-retrain \
  2>&1 | tee -a "$LOG"

echo "Done. Audit:"
"$PY" scripts/audit_thesis_runs.py || true
