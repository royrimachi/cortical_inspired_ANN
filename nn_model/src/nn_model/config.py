"""Paths and defaults for blueprint-driven models."""
from __future__ import annotations

import os
from pathlib import Path

# PartI/nn_model/src/nn_model/config.py -> parents[3] == PartI repo root
_PARTI_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_BLUEPRINT = (
    _PARTI_ROOT
    / "brain_data_extraction"
    / "data"
    / "generated"
    / "prod-run"
    / "biological_blueprint.csv"
)


def parti_root() -> Path:
    """Root of the Part I git repository."""
    return _PARTI_ROOT


def default_blueprint_path() -> Path:
    """CSV path from PARTI_BLUEPRINT_CSV or default prod-run location."""
    env = os.environ.get("PARTI_BLUEPRINT_CSV", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return _DEFAULT_BLUEPRINT.resolve()
