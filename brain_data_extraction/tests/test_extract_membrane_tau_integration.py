"""Optional integration: run ``extract_membrane_tau`` on a real O1 checkout."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mock_extraction._common import CIRCUIT_CONFIG

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_O1_TAU_EXTRACT", "") != "1",
    reason="set RUN_O1_TAU_EXTRACT=1 to run (requires brain_extract + full O1_data)",
)


def test_extract_membrane_tau_cli_smoke(tmp_path: Path) -> None:
    if not CIRCUIT_CONFIG.is_file():
        pytest.skip("circuit_config.json not present")
    out = tmp_path / "tau.json"
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    proc = subprocess.run(
        [
            sys.executable,
            str(scripts / "extract_membrane_tau.py"),
            "--circuit-config",
            str(CIRCUIT_CONFIG),
            "--output",
            str(out),
            "--sample-per-class",
            "120",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert out.is_file()
    assert '"PC"' in out.read_text(encoding="utf-8")
