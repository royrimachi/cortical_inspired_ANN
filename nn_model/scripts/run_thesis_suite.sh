#!/usr/bin/env bash
# Thesis H512 reproduction (interactive). From PartI/nn_model with parti_nn active.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${PYTHONPATH:-}:src"
exec python scripts/run_thesis_suite.py "$@"
