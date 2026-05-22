#!/usr/bin/env bash
# Run nn_model tests only inside the dedicated AI env (parti_nn), never bbp_env.
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${CONDA_DEFAULT_ENV:-}" == "bbp_env" ]] || [[ "${CONDA_PREFIX:-}" == *"/envs/bbp_env"* ]]; then
  echo "Refusing to run: you are in bbp_env (Blue Brain tooling)." >&2
  echo "Use the NN env instead:  conda activate parti_nn" >&2
  echo "Create it once with:     conda env create -f environment.yml" >&2
  exit 2
fi

if [[ "${CONDA_DEFAULT_ENV:-}" != "parti_nn" ]]; then
  echo "Warning: CONDA_DEFAULT_ENV is '${CONDA_DEFAULT_ENV:-}' (expected parti_nn)." >&2
  echo "Activate with: conda activate parti_nn" >&2
fi

export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ "${RUN_SLOW_TESTS:-}" == "1" ]]; then
  exec pytest tests -q "$@"
else
  exec pytest tests -q -m "not slow" "$@"
fi
