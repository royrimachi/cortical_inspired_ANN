#!/usr/bin/env bash
# DEPRECATED: use run_final_h512_suite.sh or train_grid_manifest.py with master_manifest.json
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
echo "NOTE: launch_p14_bio_pc2.sh is deprecated." >&2
echo "  Prefer: bash scripts/run_final_h512_suite.sh" >&2
echo "  Or:     python scripts/train_grid_manifest.py --only rnn_bio_full_H512_p14_fixedk_pure_builtin_baseline" >&2
exec bash scripts/run_final_h512_suite.sh "$@"
