"""Tests for ``nn_model.tau_config``."""

from __future__ import annotations

from pathlib import Path

import pytest

from nn_model.tau_config import (
    effective_tau_config_path,
    resolve_tau_ms,
    tau_summary_line,
)

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "membrane_tau_ms_sample.json"


def test_resolve_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PARTI_TAU_M_JSON", raising=False)
    a, b, c, d = resolve_tau_ms(
        tau_config=None,
        tau_pc_ms=None,
        tau_pv_ms=None,
        tau_sst_ms=None,
        tau_vip_ms=None,
    )
    assert (a, b, c, d) == (20.0, 10.0, 15.0, 15.0)


def test_resolve_from_json_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PARTI_TAU_M_JSON", raising=False)
    a, b, c, d = resolve_tau_ms(
        tau_config=_FIXTURE,
        tau_pc_ms=None,
        tau_pv_ms=None,
        tau_sst_ms=None,
        tau_vip_ms=None,
    )
    assert abs(a - 19.5) < 1e-9
    assert abs(b - 9.5) < 1e-9


def test_cli_override_beats_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PARTI_TAU_M_JSON", raising=False)
    a, _, _, _ = resolve_tau_ms(
        tau_config=_FIXTURE,
        tau_pc_ms=3.0,
        tau_pv_ms=None,
        tau_sst_ms=None,
        tau_vip_ms=None,
    )
    assert a == 3.0


def test_effective_tau_config_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    p = tmp_path / "x.json"
    p.write_text(
        '{"tau_ms": {"PC": 7, "PV": 8, "SST": 9, "VIP": 10}, "schema_version": 1}',
        encoding="utf-8",
    )
    monkeypatch.setenv("PARTI_TAU_M_JSON", str(p))
    eff = effective_tau_config_path(None)
    assert eff == p
    pc, _, _, _ = resolve_tau_ms(
        tau_config=None,
        tau_pc_ms=None,
        tau_pv_ms=None,
        tau_sst_ms=None,
        tau_vip_ms=None,
    )
    assert pc == 7.0
    monkeypatch.delenv("PARTI_TAU_M_JSON", raising=False)


def test_tau_summary_line_shows_file(tmp_path: Path) -> None:
    p = tmp_path / "c.json"
    p.write_text(
        '{"tau_ms": {"PC": 1, "PV": 2, "SST": 3, "VIP": 4}, "schema_version": 1}',
        encoding="utf-8",
    )
    s = tau_summary_line(tau_config=p, tau_pc_ms=1.0, tau_pv_ms=2.0, tau_sst_ms=3.0, tau_vip_ms=4.0)
    assert "PC=1" in s and str(p) in s
