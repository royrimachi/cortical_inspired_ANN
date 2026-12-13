"""Shared fixtures for nn_model tests."""

from __future__ import annotations

import pytest
from nn_model.benchmark.refs import DEFAULT_REFS, load_refs


@pytest.fixture
def cortical_refs() -> dict[str, str]:
    """Frozen benchmark refs, or skip when the gitignored local file is absent."""
    if not DEFAULT_REFS.is_file():
        pytest.skip(f"optional benchmark refs unavailable: {DEFAULT_REFS}")
    return load_refs()
