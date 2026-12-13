#!/usr/bin/env bash
# Thesis H512 reproduction (interactive). Runs in the uv workspace environment.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ -n "${PY:-}" ]]; then
  exec "$PY" scripts/run_thesis_suite.py "$@"
fi
exec uv run python scripts/run_thesis_suite.py "$@"
