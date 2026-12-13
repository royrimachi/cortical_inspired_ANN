"""Discover thesis runs from runs/biological/ and runs/artificial/ only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nn_model.manifest_paths import portable_manifest_row, to_manifest_path
from nn_model.run_layout import (
    RANDOM_ABLATION_RUN_IDS,
    THESIS_SUITE_RUN_IDS,
    VARIANT_RUN_IDS,
    art_family_from_run_id,
    art_target_b_from_run_id,
    artifacts_dir,
    artifacts_dir_random_matched,
    axis_from_run_id,
    bio_family_from_run_id,
    bio_run_dir,
    cache_path,
    canonical_run_dir,
    fashion_cache_path,
    is_bio_thesis_run_id,
    is_fashion_run_id,
    is_random_conn_run_id,
    nn_model_root,
    pixels_from_run_id,
    runs_root,
    thesis_group_for_run_id,
)

_GRU_RANDOM = "gru_bio_H512_p28_random_conn_builtin_baseline"
_GRU_CONST_TAU = "gru_bio_H512_p28_random_conn_builtin_baseline_const_tau"
_RNN_RANDOM = "rnn_bio_full_H512_p28_random_conn_builtin_baseline"
_RNN_CONST_TAU = "rnn_bio_full_H512_p28_random_conn_builtin_baseline_const_tau"
_ELMAN_PC = "rnn_bio_H512_p28_fixedk_pure_builtin_baseline"
_GRU_BASELINE = "gru_bio_H512_p28_fixedk_pure_builtin_baseline"
_VARIANT_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "gru_bio_H512_p28_fixedk_pure_builtin_baseline_no_dale_plastic",
        "gru_bio_no_dale_plastic",
        "variant_no_dale_plastic",
    ),
    (
        "gru_bio_H512_p28_fixedk_pure_builtin_baseline_shared_weff",
        "gru_bio_shared_weff",
        "variant_shared_weff",
    ),
)

_TRAINING_DEFAULTS: dict[str, Any] = {
    "weight_decay": 0.01,
    "batch_size": 64,
    "epochs": 200,
    "early_stop_patience": 10,
    "early_stop_min_epochs": 25,
    "early_stop_min_delta": 0.001,
    "safety_min_epochs": 25,
    "safety_memorization_train_acc": 0.98,
    "safety_memorization_gap": 0.12,
    "safety_val_collapse_acc": 0.12,
    "safety_val_collapse_after_epoch": 10,
    "seed": 0,
    "checkpoint_every": 50,
    "save_last_each_epoch": True,
    "allow_hparam_override": False,
    "log_every_batches": 50,
    "max_train_batches": None,
    "max_val_batches": None,
    "device": "cuda",
    "lambda_r": 1.0,
    "lambda_z": 1.0,
    "lambda_h": 1.0,
    "lambda_rec": 1.0,
    "readout_tail_steps": 5,
}


def discovery_roots(*, root: Path | None = None) -> tuple[Path, Path]:
    rr = runs_root(root)
    return rr / "biological", rr / "artificial"


def discover_run_dirs(*, root: Path | None = None) -> dict[str, Path]:
    """Map run_id (folder basename) -> directory containing config.json."""
    out: dict[str, Path] = {}
    for base in discovery_roots(root=root):
        if not base.is_dir():
            continue
        for cfg in base.rglob("config.json"):
            run_dir = cfg.parent
            rid = run_dir.name
            if rid in out and out[rid] != run_dir:
                raise ValueError(f"duplicate run_id {rid!r}: {out[rid]} vs {run_dir}")
            out[rid] = run_dir.resolve()
    return out


def _phase_from_run_id(run_id: str) -> str:
    if is_bio_thesis_run_id(run_id):
        return "BIO"
    if run_id.startswith(("art_gru", "art_rnn")):
        return "ART"
    raise ValueError(f"unknown run_id prefix: {run_id}")


def _model_family_from_run_id(run_id: str) -> str:
    if run_id.startswith("gru_bio"):
        return "gru"
    if "rnn_bio_full" in run_id:
        return "rnnfull"
    if "rnn_bio" in run_id:
        return "rnn"
    if run_id.startswith("art_gru"):
        return "gru"
    if run_id.startswith("art_rnn"):
        return "rnn"
    raise ValueError(f"unknown run_id: {run_id}")


def _attach_paths(row: dict[str, Any], *, root: Path) -> dict[str, Any]:
    rid = str(row["run_id"])
    phase = str(row["phase"])
    p = int(row.get("p", row.get("pixels_per_step", pixels_from_run_id(rid))))
    out = dict(row)

    if is_random_conn_run_id(rid):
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
            from nn_model.run_layout import bio_fashion_run_dir

            fam = bio_family_from_run_id(rid)
            out["output_dir"] = to_manifest_path(
                bio_fashion_run_dir(fam, p, rid, root=root), nn_root=root
            )
        else:
            from nn_model.run_layout import art_fashion_run_dir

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
        from nn_model.run_layout import art_run_dir

        fam = art_family_from_run_id(rid)
        tb = int(out["reference_target_B"])
        art = artifacts_dir(root)
        out["artifacts_dir"] = to_manifest_path(art, nn_root=root)
        out["cache_path"] = to_manifest_path(cache_path(p, root=root), nn_root=root)
        out["output_dir"] = to_manifest_path(art_run_dir(fam, p, tb, rid, root=root), nn_root=root)
    else:
        raise ValueError(f"unknown phase for {rid}: {phase}")

    if out.get("tau_source") == "extracted":
        from nn_model.manifest_paths import bde_root

        tau_path = bde_root(root) / "data/generated/prod-run/membrane_tau_ms.json"
        out["tau_config"] = to_manifest_path(tau_path, nn_root=root)
    elif "tau_config" not in out:
        out["tau_config"] = None

    return out


def row_from_config(
    run_id: str, run_dir: Path, cfg: dict[str, Any], *, root: Path
) -> dict[str, Any]:
    """Build a manifest row from an on-disk config.json (folder name is authoritative run_id)."""
    phase = _phase_from_run_id(run_id)
    p = int(cfg.get("pixels_per_step", pixels_from_run_id(run_id)))
    cell = cfg.get("cell") or {}

    row: dict[str, Any] = {
        "phase": phase,
        "run_id": run_id,
        "cell_type": str(cfg.get("cell_type") or cell.get("cell_type", "")),
        "model_family": _model_family_from_run_id(run_id),
        "pixels_per_step": p,
        "input_dim": int(cfg.get("input_dim", p)),
        "p": p,
        "axis_change": axis_from_run_id(run_id),
        "H_tag": "H512",
        "lr": float(cfg.get("lr", 0.001)),
        "grad_clip_max": float(cfg.get("grad_clip_max", 0.0)),
        "tau_source": str(cfg.get("tau_source", "builtin")),
        "readout_pool": str(cfg.get("readout_pool", "last")),
        "readout_bins": list(cfg.get("readout_bins", ["L6_PC", "L5_PC"])),
        "input_bins": list(
            cfg.get("thalamic_targets") or cfg.get("input_bins", ["L4_PC", "L6_PC"])
        ),
    }
    row.update(_TRAINING_DEFAULTS)

    if phase == "ART":
        row["model_type"] = row["model_family"]
        row["reference_target_B"] = art_target_b_from_run_id(run_id)
        if cfg.get("hidden_size") is not None:
            row["hidden_size"] = int(cfg["hidden_size"])
        else:
            from nn_model_artificial.param_match import solve_hidden_size

            h, _, _ = solve_hidden_size(
                int(row["reference_target_B"]),
                model_type=str(row["model_family"]),
                input_dim=p,
            )
            row["hidden_size"] = int(h)
    if is_fashion_run_id(run_id):
        row["dataset"] = "fashion_mnist"

    if run_id.endswith("_const_tau"):
        row["tau_uniform_ms"] = float(cfg.get("tau_uniform_ms", 20.0))
    elif cfg.get("tau_uniform_ms") is not None:
        row["tau_uniform_ms"] = float(cfg["tau_uniform_ms"])

    if cfg.get("train_augment"):
        row["train_augment"] = cfg["train_augment"]

    row = _attach_paths(row, root=root)
    row["group"] = thesis_group_for_run_id(run_id)
    if row["group"] == "unknown" and is_random_conn_run_id(run_id):
        row["group"] = "random_conn"
    return portable_manifest_row(row, nn_root=root)


def _load_template_cfg(discovered: dict[str, Path], run_id: str) -> dict[str, Any]:
    run_dir = discovered.get(run_id)
    if run_dir and (run_dir / "config.json").is_file():
        return json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return {}


def synthesize_gru_random_conn_row(
    discovered: dict[str, Path],
    *,
    root: Path,
    const_tau: bool,
) -> dict[str, Any]:
    """Manifest row for missing GRU random_conn (heterogeneous or const_tau)."""
    run_id = _GRU_CONST_TAU if const_tau else _GRU_RANDOM
    template_cfg = _load_template_cfg(discovered, _RNN_CONST_TAU if const_tau else _RNN_RANDOM)
    row: dict[str, Any] = {
        "phase": "BIO",
        "run_id": run_id,
        "cell_type": "gru_bio",
        "model_family": "gru",
        "pixels_per_step": 28,
        "input_dim": 28,
        "p": 28,
        "axis_change": "random_conn_baseline",
        "H_tag": "H512",
        "lr": (float(template_cfg.get("lr", 0.005)) if const_tau else 0.001),
        "grad_clip_max": (float(template_cfg.get("grad_clip_max", 10.0)) if const_tau else 0.0),
        "tau_source": "builtin",
        "readout_pool": str(template_cfg.get("readout_pool", "last")),
        "readout_bins": list(template_cfg.get("readout_bins", ["L6_PC", "L5_PC"])),
        "input_bins": list(
            template_cfg.get("thalamic_targets")
            or template_cfg.get("input_bins", ["L4_PC", "L6_PC"])
        ),
        "reference_brain_run_id": "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
        "reference_art_run_id": "art_gru_H512_p28_B11951",
        "pending_train": True,
    }
    if const_tau:
        row["tau_uniform_ms"] = float(template_cfg.get("tau_uniform_ms", 20.0))
    row.update(_TRAINING_DEFAULTS)
    if "checkpoint_every" in template_cfg:
        row["checkpoint_every"] = int(template_cfg["checkpoint_every"])
    row = _attach_paths(row, root=root)
    row["group"] = "random_conn"
    return portable_manifest_row(row, nn_root=root)


def synthesize_rnn_random_conn_row(
    discovered: dict[str, Path],
    *,
    root: Path,
    const_tau: bool = False,
) -> dict[str, Any]:
    """Manifest row for a missing RNN-full random_conn baseline."""
    run_id = _RNN_CONST_TAU if const_tau else _RNN_RANDOM
    template_cfg = _load_template_cfg(discovered, _RNN_CONST_TAU if const_tau else _RNN_RANDOM)
    row: dict[str, Any] = {
        "phase": "BIO",
        "run_id": run_id,
        "cell_type": "rnn_bio_full",
        "model_family": "rnnfull",
        "pixels_per_step": 28,
        "input_dim": 28,
        "p": 28,
        "axis_change": "random_conn_baseline",
        "H_tag": "H512",
        "lr": float(template_cfg.get("lr", 0.005)),
        "grad_clip_max": float(template_cfg.get("grad_clip_max", 10.0)),
        "tau_source": "builtin",
        "readout_pool": str(template_cfg.get("readout_pool", "last")),
        "readout_bins": list(template_cfg.get("readout_bins", ["L6_PC", "L5_PC"])),
        "input_bins": list(
            template_cfg.get("thalamic_targets")
            or template_cfg.get("input_bins", ["L4_PC", "L6_PC"])
        ),
        "reference_brain_run_id": "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
        "pending_train": True,
    }
    if const_tau:
        row["tau_uniform_ms"] = float(template_cfg.get("tau_uniform_ms", 20.0))
    row.update(_TRAINING_DEFAULTS)
    if "checkpoint_every" in template_cfg:
        row["checkpoint_every"] = int(template_cfg["checkpoint_every"])
    row = _attach_paths(row, root=root)
    row["group"] = "random_conn"
    return portable_manifest_row(row, nn_root=root)


def synthesize_elman_pc_row(
    discovered: dict[str, Path],
    *,
    root: Path,
) -> dict[str, Any]:
    """Manifest row for missing cortical Elman PC-only p28 baseline."""
    template_cfg = _load_template_cfg(
        discovered, "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline"
    )
    row: dict[str, Any] = {
        "phase": "BIO",
        "run_id": _ELMAN_PC,
        "cell_type": "rnn_bio",
        "model_family": "rnn",
        "pixels_per_step": 28,
        "input_dim": 28,
        "p": 28,
        "axis_change": "baseline",
        "H_tag": "H512",
        "lr": float(template_cfg.get("lr", 0.005)),
        "grad_clip_max": float(template_cfg.get("grad_clip_max", 10.0)),
        "tau_source": "builtin",
        "readout_pool": str(template_cfg.get("readout_pool", "last")),
        "readout_bins": list(template_cfg.get("readout_bins", ["L6_PC", "L5_PC"])),
        "input_bins": list(
            template_cfg.get("thalamic_targets")
            or template_cfg.get("input_bins", ["L4_PC", "L6_PC"])
        ),
        "reference_brain_run_id": "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
        "pending_train": True,
    }
    row.update(_TRAINING_DEFAULTS)
    if "checkpoint_every" in template_cfg:
        row["checkpoint_every"] = int(template_cfg["checkpoint_every"])
    row = _attach_paths(row, root=root)
    row["group"] = "elman_pc"
    return portable_manifest_row(row, nn_root=root)


def ensure_random_conn_bio_pair(
    rows_by_id: dict[str, dict[str, Any]],
    discovered: dict[str, Path],
    *,
    root: Path,
) -> None:
    if _GRU_RANDOM not in discovered and _GRU_RANDOM not in rows_by_id:
        rows_by_id[_GRU_RANDOM] = synthesize_gru_random_conn_row(
            discovered, root=root, const_tau=False
        )
    if _GRU_CONST_TAU not in discovered and _GRU_CONST_TAU not in rows_by_id:
        rows_by_id[_GRU_CONST_TAU] = synthesize_gru_random_conn_row(
            discovered, root=root, const_tau=True
        )
    if _RNN_RANDOM not in discovered and _RNN_RANDOM not in rows_by_id:
        rows_by_id[_RNN_RANDOM] = synthesize_rnn_random_conn_row(discovered, root=root)
    if _RNN_CONST_TAU not in discovered and _RNN_CONST_TAU not in rows_by_id:
        rows_by_id[_RNN_CONST_TAU] = synthesize_rnn_random_conn_row(
            discovered, root=root, const_tau=True
        )


def ensure_elman_pc_baseline(
    rows_by_id: dict[str, dict[str, Any]],
    discovered: dict[str, Path],
    *,
    root: Path,
) -> None:
    if _ELMAN_PC not in discovered and _ELMAN_PC not in rows_by_id:
        rows_by_id[_ELMAN_PC] = synthesize_elman_pc_row(discovered, root=root)


def synthesize_variant_row(
    discovered: dict[str, Path],
    *,
    root: Path,
    run_id: str,
    cell_type: str,
    axis_change: str,
) -> dict[str, Any]:
    """Manifest row for GRU-bio structural variants (no-Dale plastic, shared W_eff)."""
    template_cfg = _load_template_cfg(discovered, _GRU_BASELINE)
    row: dict[str, Any] = {
        "phase": "BIO",
        "run_id": run_id,
        "cell_type": cell_type,
        "model_family": "gru",
        "pixels_per_step": 28,
        "input_dim": 28,
        "p": 28,
        "axis_change": axis_change,
        "H_tag": "H512",
        "lr": float(template_cfg.get("lr", 0.001)),
        "grad_clip_max": float(template_cfg.get("grad_clip_max", 0.0)),
        "tau_source": "builtin",
        "readout_pool": str(template_cfg.get("readout_pool", "last")),
        "readout_bins": list(template_cfg.get("readout_bins", ["L6_PC", "L5_PC"])),
        "input_bins": list(
            template_cfg.get("thalamic_targets")
            or template_cfg.get("input_bins", ["L4_PC", "L6_PC"])
        ),
        "reference_brain_run_id": _GRU_BASELINE,
        "pending_train": True,
    }
    row.update(_TRAINING_DEFAULTS)
    if "checkpoint_every" in template_cfg:
        row["checkpoint_every"] = int(template_cfg["checkpoint_every"])
    row = _attach_paths(row, root=root)
    row["group"] = "variants"
    return portable_manifest_row(row, nn_root=root)


def ensure_variant_rows(
    rows_by_id: dict[str, dict[str, Any]],
    discovered: dict[str, Path],
    *,
    root: Path,
) -> None:
    for run_id, cell_type, axis_change in _VARIANT_SPECS:
        if run_id in discovered or run_id in rows_by_id:
            continue
        rows_by_id[run_id] = synthesize_variant_row(
            discovered,
            root=root,
            run_id=run_id,
            cell_type=cell_type,
            axis_change=axis_change,
        )


def ensure_hyperparams_rows(
    rows_by_id: dict[str, dict[str, Any]],
    discovered: dict[str, Path],
    *,
    root: Path,
) -> None:
    """Fill manifest rows from hyperparams.json when runs are not on disk (e.g. archived)."""
    from nn_model.thesis_manifest import row_from_hyperparams_run_id

    for run_id in sorted(THESIS_SUITE_RUN_IDS):
        if run_id in rows_by_id:
            continue
        row = row_from_hyperparams_run_id(run_id, root=root)
        if row is None:
            continue
        if run_id not in discovered:
            row = dict(row)
            row["pending_train"] = True
        rows_by_id[run_id] = row


def discover_manifest_rows(*, root: Path | None = None) -> list[dict[str, Any]]:
    base = nn_model_root(root)
    discovered = discover_run_dirs(root=base)
    rows_by_id: dict[str, dict[str, Any]] = {}

    for run_id, run_dir in sorted(discovered.items()):
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        row = row_from_config(run_id, run_dir, cfg, root=base)
        canon = canonical_run_dir(run_id, root=base)
        if run_dir.resolve() != canon.resolve():
            row["discovered_dir"] = to_manifest_path(run_dir, nn_root=base)
            row["output_dir"] = to_manifest_path(canon, nn_root=base)
        rows_by_id[run_id] = row

    # Curated hyperparameters win over synthesized placeholders for missing runs.
    ensure_hyperparams_rows(rows_by_id, discovered, root=base)
    ensure_random_conn_bio_pair(rows_by_id, discovered, root=base)
    ensure_elman_pc_baseline(rows_by_id, discovered, root=base)
    ensure_variant_rows(rows_by_id, discovered, root=base)

    missing = THESIS_SUITE_RUN_IDS - set(rows_by_id)
    if missing:
        raise ValueError(
            f"cannot build manifest rows for: {sorted(missing)} "
            "(add to hyperparams.json or a synthesize_* helper)"
        )
    return [rows_by_id[rid] for rid in sorted(THESIS_SUITE_RUN_IDS)]


def discovery_index(rows: list[dict[str, Any]], *, root: Path | None = None) -> dict[str, Any]:
    """Summary for manifest header: counts and pending_train flags."""
    base = nn_model_root(root)
    discovered = discover_run_dirs(root=base)
    pending = [
        str(r["run_id"])
        for r in rows
        if r.get("pending_train") or str(r["run_id"]) not in discovered
    ]
    return {
        "discovered_on_disk": len(discovered),
        "manifest_rows": len(rows),
        "pending_train": pending,
        "random_conn_bio": sorted(RANDOM_ABLATION_RUN_IDS),
        "variants": sorted(VARIANT_RUN_IDS),
    }
