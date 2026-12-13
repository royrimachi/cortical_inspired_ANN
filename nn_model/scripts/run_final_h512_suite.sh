#!/usr/bin/env bash
# Deprecated: use scripts/run_thesis_suite.sh (--group final for the same 22 runs).
echo "Note: use bash scripts/run_thesis_suite.sh (canonical; 40 runs)." >&2
# Interactive final H512 suite: preflight -> scan -> train selected runs.
#   cd PartI/nn_model
#   bash scripts/run_final_h512_suite.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ -n "${PY:-}" ]]; then
  exec "$PY" scripts/run_final_h512_suite.py "$@"
fi
exec uv run python scripts/run_final_h512_suite.py "$@"
