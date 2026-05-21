"""Optional CLI smoke for ``scripts/check_rnn_dynamics.py`` (marked slow)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_rnn_dynamics.py"
TOY = ROOT / "tests" / "fixtures" / "toy_blueprint.csv"


@pytest.mark.slow
def test_check_rnn_dynamics_cli_smoke(tmp_path: Path) -> None:
    assert SCRIPT.is_file()
    out_png = tmp_path / "dyn.png"
    out_csv = tmp_path / "series.csv"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--csv",
            str(TOY),
            "--n-per-bin",
            "2",
            "--steps",
            "5",
            "--legacy-scale",
            "--output",
            str(out_png),
            "--csv-series",
            str(out_csv),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert out_png.is_file()
    assert out_csv.is_file()
    assert "global_max_abs_h=" in proc.stdout
    text = out_csv.read_text()
    assert "mean_abs_h" in text
    assert "L4_PC" in text
