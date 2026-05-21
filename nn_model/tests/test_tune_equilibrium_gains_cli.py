"""Smoke test for ``scripts/tune_equilibrium_gains.py`` (2D gain grid, short metric window)."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

NN_MODEL_ROOT = Path(__file__).resolve().parents[1]
_FIXTURE = NN_MODEL_ROOT / "tests" / "fixtures" / "toy_blueprint.csv"
_SCRIPT = NN_MODEL_ROOT / "scripts" / "tune_equilibrium_gains.py"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_tune_equilibrium_gains_grid_smoke(tmp_path: Path) -> None:
    out_csv = tmp_path / "gain_grid_results.csv"
    env = {**os.environ, "PYTHONPATH": str(NN_MODEL_ROOT / "src")}
    cmd = [
        sys.executable,
        str(_SCRIPT),
        "--csv",
        str(_FIXTURE),
        "--global-gains",
        "0.05,0.06",
        "--inh-gains",
        "1,2",
        "--steps",
        "12",
        "--metric-t0",
        "5",
        "--metric-t1",
        "10",
        "--n-per-bin-mode",
        "uniform",
        "--n-per-bin",
        "2",
        "--synapse-mult-cap",
        "0",
        "--out-csv",
        str(out_csv),
    ]
    proc = subprocess.run(cmd, cwd=str(NN_MODEL_ROOT), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, (proc.stdout or "") + (proc.stderr or "")
    assert "WINNING global_gain=" in proc.stdout
    assert out_csv.is_file()
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 4
    for r in rows:
        assert "stability_score" in r
        assert "all_finite" in r
