"""Path and grid helpers for gatekeeper_elman_sweep (no GPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "gatekeeper_elman_sweep.py"


def _load_sweep_module():
    spec = importlib.util.spec_from_file_location("gatekeeper_elman_sweep", _SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resolve_run_dir_uses_tag_subdir(tmp_path: Path) -> None:
    mod = _load_sweep_module()
    out = tmp_path / "elman_gatekeeper_sweep"
    run = mod.resolve_run_dir(out, "p16_90_v1")
    assert run == out / "p16_90_v1"


def test_two_tags_do_not_share_csv_path(tmp_path: Path) -> None:
    mod = _load_sweep_module()
    out = tmp_path / "sweep_root"
    a = mod.resolve_run_dir(out, "tag_a") / "sweep_results.csv"
    b = mod.resolve_run_dir(out, "tag_b") / "sweep_results.csv"
    assert a != b


def test_trial_grid_p16_has_six_trials() -> None:
    mod = _load_sweep_module()
    g = mod.trial_grid("p16")
    assert len(g) == 6
    assert all(t["grad_clip_max"] == 0.0 for t in g)


def test_trial_grid_default_unchanged() -> None:
    mod = _load_sweep_module()
    assert len(mod.trial_grid("default")) == 4


def test_trial_grid_unknown_raises() -> None:
    mod = _load_sweep_module()
    with pytest.raises(ValueError, match="unknown grid"):
        mod.trial_grid("bogus")
