"""Unit tests for HOC proxy parsing and JSON helpers (no bluepysnap)."""

from __future__ import annotations

import json
from pathlib import Path

import membrane_tau_lib as mtl


def test_parse_hoc_cadpyr_sample() -> None:
    hoc = """
proc biophys() {
  forsec CellRef.all {
    Ra = 100
    g_pas = 5.6637803527198737e-05
    e_pas = -84.0
  }
  forsec CellRef.somatic {
    cm = 1
    ena = 50
  }
}
"""
    cm, g = mtl.parse_hoc_somatic_cm_and_all_g_pas(hoc)
    assert cm == 1.0
    assert abs(g - 5.6637803527198737e-05) < 1e-12
    tau = mtl.tau_ms_hoc_soma_proxy(cm, g)
    assert 17.0 < tau < 18.0


def test_parse_hoc_missing_returns_none() -> None:
    assert mtl.parse_hoc_somatic_cm_and_all_g_pas("no biophys here") == (None, None)


def test_validate_tau_ms_json_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "t.json"
    mtl.write_tau_json(
        p,
        tau_ms={"PC": 19.0, "PV": 11.0, "SST": 14.0, "VIP": 16.0},
        source="hoc_soma_proxy",
        circuit_config=Path("/tmp/circuit_config.json"),
        extra={"note": "test"},
    )
    data = json.loads(p.read_text(encoding="utf-8"))
    out = mtl.validate_tau_ms_json(data)
    assert out["PC"] == 19.0


def test_membrane_related_property_names() -> None:
    names = ["layer", "mtype", "model_template", "x", "rotation_angle"]
    mem = mtl.membrane_related_property_names(names)
    assert "model_template" in mem


def test_pick_model_column() -> None:
    assert mtl.pick_model_column(["a", "model_template", "z"]) == "model_template"
    assert mtl.pick_model_column(["a", "b"]) is None
