"""Tests for filesystem run discovery and layout."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nn_model.run_discovery import discover_manifest_rows, discover_run_dirs
from nn_model.run_layout import (
    RANDOM_ABLATION_RUN_IDS,
    axis_from_run_id,
    bio_family_from_run_id,
    canonical_run_dir,
    is_random_conn_run_id,
    load_manifest_run_ids,
)


def test_axis_random_conn_before_baseline():
    rid = "gru_bio_H512_p28_random_conn_builtin_baseline"
    assert axis_from_run_id(rid) == "random_conn_baseline"
    assert axis_from_run_id(rid + "_const_tau") == "random_conn_baseline"


def test_canonical_random_conn_paths(nn_model_root: Path):
    for rid in RANDOM_ABLATION_RUN_IDS:
        p = canonical_run_dir(rid, root=nn_model_root)
        assert "random_conn_baseline" in p.parts
        assert p.name == rid


def test_bio_family_rnn_bio_full_before_rnn_bio(nn_model_root: Path):
    full_id = "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline"
    pc_id = "rnn_bio_H512_p28_fixedk_pure_builtin_baseline"
    assert bio_family_from_run_id(full_id) == "rnnfull"
    assert bio_family_from_run_id(pc_id) == "rnn"
    full_path = canonical_run_dir(full_id, root=nn_model_root)
    pc_path = canonical_run_dir(pc_id, root=nn_model_root)
    assert "rnnfull" in full_path.parts
    assert "rnn" in pc_path.parts
    assert "rnnfull" not in pc_path.parts


def test_discover_bio_art_only(nn_model_root: Path):
    discovered = discover_run_dirs(root=nn_model_root)
    assert discovered
    for run_dir in discovered.values():
        rel = run_dir.relative_to(nn_model_root / "runs")
        top = rel.parts[0]
        assert top in ("biological", "artificial"), rel


def test_manifest_includes_gru_const_tau_when_missing(nn_model_root: Path):
    rows = discover_manifest_rows(root=nn_model_root)
    ids = {str(r["run_id"]) for r in rows}
    assert "gru_bio_H512_p28_random_conn_builtin_baseline_const_tau" in ids
    assert len(rows) == 45


def test_random_conn_bio_four_ids():
    assert len(RANDOM_ABLATION_RUN_IDS) == 4
    for rid in RANDOM_ABLATION_RUN_IDS:
        assert is_random_conn_run_id(rid)


def test_load_manifest_run_ids_matches_discovery(nn_model_root: Path):
    manifest = nn_model_root / "grids" / "thesis_suite" / "thesis_manifest.json"
    if not manifest.is_file():
        pytest.skip("manifest not built")
    ids = load_manifest_run_ids(root=nn_model_root)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(ids) == len(payload["runs"])
    assert len(ids) == 45


@pytest.fixture
def nn_model_root() -> Path:
    return Path(__file__).resolve().parents[1]
