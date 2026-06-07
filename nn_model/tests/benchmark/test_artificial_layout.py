"""Tests for artificial_v2 benchmark directory layout."""

from __future__ import annotations

from pathlib import Path

from nn_model.benchmark.artificial_layout import (
    checkpoint_root,
    parse_suite_dir,
    suite_dir,
    suite_tag,
)


def test_suite_tag_and_paths() -> None:
    assert suite_tag(16, "A", "20260525") == "p16_A_20260525"
    s = suite_dir(16, "B", "20260525")
    assert s.name == "p16_B_20260525"
    assert s.parts[-3:-1] == ("artificial", "suites")
    g = checkpoint_root("gru", "B", 16, "20260525")
    assert g.name == "p16_20260525"
    assert g.parts[-3:] == ("gru", "B", "p16_20260525")


def test_parse_suite_dir() -> None:
    assert parse_suite_dir(Path("p16_A_20260525")) == (16, "A", "20260525")
    assert parse_suite_dir(Path("p28_B_20260525")) == (28, "B", "20260525")
    assert parse_suite_dir(Path("legacy_suite")) is None
