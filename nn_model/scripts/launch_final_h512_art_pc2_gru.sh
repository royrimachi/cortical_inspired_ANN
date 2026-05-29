#!/usr/bin/env bash
# DEPRECATED: use run_final_h512_suite.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
echo "NOTE: launch_final_h512_art_pc2_gru.sh is deprecated. Use: bash scripts/run_final_h512_suite.sh" >&2
exec bash scripts/run_final_h512_suite.sh "$@"
