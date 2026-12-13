#!/usr/bin/env bash
# Run nn_model tests inside the uv workspace environment (never the bbp_env).
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${CONDA_DEFAULT_ENV:-}" == "bbp_env" ]] || [[ "${CONDA_PREFIX:-}" == *"/envs/bbp_env"* ]]; then
  echo "Refusing to run: you are in bbp_env (Blue Brain extraction tooling)." >&2
  echo "Use the uv workspace instead: uv run bash run_tests.sh" >&2
  exit 2
fi

export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ "${RUN_SLOW_TESTS:-}" == "1" ]]; then
  PYTEST_ARGS=(tests -q)
else
  PYTEST_ARGS=(tests -q -m "not slow")
fi

if command -v uv >/dev/null 2>&1; then
  exec uv run pytest "${PYTEST_ARGS[@]}" "$@"
fi

exec pytest "${PYTEST_ARGS[@]}" "$@"
