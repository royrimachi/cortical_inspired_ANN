"""Build thesis-suite manifest rows (hyperparams + canonical paths). No legacy grid deps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nn_model.manifest_paths import bde_root, portable_manifest_row, to_manifest_path
from nn_model.run_layout import (
    RANDOM_ABLATION_RUN_IDS,
    THESIS_SUITE_RUN_IDS,
    art_fashion_run_dir,
    art_family_from_run_id,
    art_run_dir,
    art_target_b_from_run_id,
    artifacts_dir,
    artifacts_dir_random_matched,
    axis_from_run_id,
    bio_family_from_run_id,
    bio_fashion_run_dir,
    bio_run_dir,
    cache_path,
    fashion_cache_path,
    is_fashion_run_id,
    pixels_from_run_id,
    thesis_group_for_run_id,
)

_HYPERPARAMS = Path(__file__).resolve().parents[2] / "grids" / "thesis_suite" / "hyperparams.json"
_TAU_REL = Path("data/generated/prod-run/membrane_tau_ms.json")


def hyperparams_path() -> Path:
    return _HYPERPARAMS


def _load_hyperparams() -> list[dict[str, Any]]:
    if not _HYPERPARAMS.is_file():
        raise FileNotFoundError(
            f"Missing {_HYPERPARAMS}. Run: python grids/thesis_suite/build_thesis_manifest.py"
        )
    payload = json.loads(_HYPERPARAMS.read_text(encoding="utf-8"))
    return list(payload["runs"])


def _attach_paths(row: dict[str, Any], *, root: Path) -> dict[str, Any]:
    rid = str(row["run_id"])
    phase = str(row["phase"])
    p = int(row.get("p", row.get("pixels_per_step", pixels_from_run_id(rid))))
    out = dict(row)

    if rid in RANDOM_ABLATION_RUN_IDS:
        art = artifacts_dir_random_matched(root)
        out["artifacts_dir"] = to_manifest_path(art, nn_root=root)
        out["cache_path"] = to_manifest_path(art / f"pmnist_cache_p{p}.pt", nn_root=root)
        out["output_dir"] = to_manifest_path(
            bio_run_dir(bio_family_from_run_id(rid), p, axis_from_run_id(rid), rid, root=root),
            nn_root=root,
        )
    elif is_fashion_run_id(rid):
        art = artifacts_dir(root)
        out["artifacts_dir"] = to_manifest_path(art, nn_root=root)
        out["cache_path"] = to_manifest_path(fashion_cache_path(p, root=root), nn_root=root)
        if phase == "BIO":
            fam = bio_family_from_run_id(rid)
            out["output_dir"] = to_manifest_path(
                bio_fashion_run_dir(fam, p, rid, root=root), nn_root=root
            )
        else:
            fam = art_family_from_run_id(rid)
            tb = art_target_b_from_run_id(rid)
            out["output_dir"] = to_manifest_path(
                art_fashion_run_dir(fam, p, tb, rid, root=root), nn_root=root
            )
    elif phase == "BIO":
        fam = bio_family_from_run_id(rid)
        axis = str(out.get("axis_change") or axis_from_run_id(rid))
        art = artifacts_dir(root)
        out["artifacts_dir"] = to_manifest_path(art, nn_root=root)
        out["cache_path"] = to_manifest_path(cache_path(p, root=root), nn_root=root)
        out["output_dir"] = to_manifest_path(
            bio_run_dir(fam, p, axis, rid, root=root), nn_root=root
        )
    elif phase == "ART":
        fam = art_family_from_run_id(rid)
        tb = int(out["reference_target_B"])
        art = artifacts_dir(root)
        out["artifacts_dir"] = to_manifest_path(art, nn_root=root)
        out["cache_path"] = to_manifest_path(cache_path(p, root=root), nn_root=root)
        out["output_dir"] = to_manifest_path(
            art_run_dir(fam, p, tb, rid, root=root), nn_root=root
        )
    else:
        raise ValueError(f"unknown phase for {rid}: {phase}")

    if out.get("tau_source") == "extracted":
        tau_path = bde_root(root) / _TAU_REL
        out["tau_config"] = to_manifest_path(tau_path, nn_root=root)
    elif "tau_config" not in out:
        out["tau_config"] = None

    return out


def row_from_hyperparams_run_id(
    run_id: str, *, root: Path | None = None
) -> dict[str, Any] | None:
    """Manifest row from hyperparams.json, or None if run_id is not listed there."""
    from nn_model.run_layout import nn_model_root

    base = nn_model_root(root)
    for raw in _load_hyperparams():
        if str(raw["run_id"]) != run_id:
            continue
        row = _attach_paths(raw, root=base)
        row["group"] = thesis_group_for_run_id(run_id)
        return portable_manifest_row(row, nn_root=base)
    return None


def build_all_rows(*, root: Path | None = None) -> list[dict[str, Any]]:
    """All thesis hyperparams runs (40 in hyperparams.json) with portable paths."""
    from nn_model.run_layout import nn_model_root

    base = nn_model_root(root)
    rows_by_id: dict[str, dict[str, Any]] = {}
    for raw in _load_hyperparams():
        rid = str(raw["run_id"])
        if rid not in THESIS_SUITE_RUN_IDS:
            continue
        row = row_from_hyperparams_run_id(rid, root=base)
        if row is not None:
            rows_by_id[rid] = row

    missing = THESIS_SUITE_RUN_IDS - set(rows_by_id)
    if missing:
        raise ValueError(f"hyperparams.json missing run_ids: {sorted(missing)}")

    return [rows_by_id[rid] for rid in sorted(THESIS_SUITE_RUN_IDS)]


def build_final_rows(*, root: Path | None = None) -> list[dict[str, Any]]:
    from nn_model.run_layout import FINAL_RUN_IDS

    return [r for r in build_all_rows(root=root) if str(r["run_id"]) in FINAL_RUN_IDS]
