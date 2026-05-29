#!/usr/bin/env bash
# Interactive final H512 suite: preflight → scan → train selected runs.
#   cd PartI/nn_model
#   bash scripts/run_final_h512_suite.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [ -z "${PY:-}" ]; then
  for cand in \
    "${HOME}/miniconda3/envs/parti_nn/bin/python" \
    "/home/tfg/miniconda3/envs/parti_nn/bin/python" \
    "$(command -v python3 2>/dev/null || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      PY="$cand"
      break
    fi
  done
fi
export PY="${PY:-python3}"
export PYTHONPATH="$REPO_ROOT/src"

exec "$PY" scripts/run_final_h512_suite.py "$@"
