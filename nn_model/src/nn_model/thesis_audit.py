"""Audit thesis-suite runs for completeness, config trust, and manifest coherence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nn_model.manifest_paths import resolve_manifest_path
from nn_model.run_layout import (
    artifacts_dir,
    artifacts_dir_random_matched,
    cache_path,
    canonical_run_dir,
    fashion_cache_path,
    is_complete,
    is_fashion_run_id,
    is_random_conn_run_id,
    load_manifest_run_ids,
    pixels_from_run_id,
    resolve_run_dir,
    thesis_group_for_run_id,
)

_REQUIRED_FILES = ("config.json", "metrics.csv", "best_meta.json", "best_model.pt")

_GRU_RANDOM_CONN = "gru_bio_H512_p28_random_conn_builtin_baseline"
_GRU_RANDOM_CONN_CONST = "gru_bio_H512_p28_random_conn_builtin_baseline_const_tau"

_MANIFEST_COMPARE_KEYS = (
    "lr",
    "grad_clip_max",
    "tau_source",
    "readout_pool",
    "pixels_per_step",
    "cell_type",
    "model_type",
    "phase",
)


@dataclass
class AuditResult:
    run_id: str
    status: str  # complete | pending | untrusted | error
    val_acc: float | None = None
    best_epoch: int | None = None
    run_dir: str = ""
    group: str = ""
    issues: list[str] = field(default_factory=list)

    @property
    def skip_training(self) -> bool:
        return self.status == "complete"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _files_are_byte_identical(a: Path, b: Path) -> bool:
    if not a.is_file() or not b.is_file():
        return False
    h1 = hashlib.md5(a.read_bytes()).hexdigest()
    h2 = hashlib.md5(b.read_bytes()).hexdigest()
    return h1 == h2


def expected_cache_path(run_id: str, p: int, *, root: Path) -> Path:
    if is_random_conn_run_id(run_id):
        return artifacts_dir_random_matched(root) / f"pmnist_cache_p{p}.pt"
    if is_fashion_run_id(run_id):
        return fashion_cache_path(p, root=root)
    return cache_path(p, root=root)


def expected_artifacts_dir(run_id: str, *, root: Path) -> Path:
    if is_random_conn_run_id(run_id):
        return artifacts_dir_random_matched(root)
    return artifacts_dir(root)


def _trust_checks(
    run_id: str,
    run_dir: Path,
    cfg: dict[str, Any],
    *,
    nn_root: Path,
) -> list[str]:
    issues: list[str] = []
    cache_raw = cfg.get("cache_path")
    if cache_raw:
        cache_p = Path(str(cache_raw))
        if is_fashion_run_id(run_id) and "pfashion_mnist_cache" not in str(cache_p):
            issues.append("fashion run but cache_path is not pfashion_mnist_cache")
        try:
            p = int(cfg.get("pixels_per_step", pixels_from_run_id(run_id)))
            exp = expected_cache_path(run_id, p, root=nn_root)
            cache_res = cache_p.resolve()
            exp_res = exp.resolve()
            if cache_res != exp_res and not _files_are_byte_identical(cache_res, exp_res):
                issues.append(f"cache_path {cache_p} != expected {exp}")
        except (OSError, ValueError):
            if is_random_conn_run_id(run_id) and "random_matched" not in str(cache_p):
                issues.append("random_conn run but cache_path is not random_matched")
            elif not is_fashion_run_id(run_id) and "fixedk_pure" not in str(cache_p):
                issues.append(f"cache_path not canonical or missing: {cache_p}")
    tau_u = cfg.get("tau_uniform_ms")
    if run_id == _GRU_RANDOM_CONN and tau_u is not None:
        issues.append("tau_uniform_ms set on heterogeneous random-conn run")
    if run_id == _GRU_RANDOM_CONN:
        const_dir = run_dir.parent / _GRU_RANDOM_CONN_CONST
        ckpt = run_dir / "best_model.pt"
        const_ckpt = const_dir / "best_model.pt"
        if ckpt.is_file() and const_ckpt.is_file():
            h1 = hashlib.md5(ckpt.read_bytes()).hexdigest()
            h2 = hashlib.md5(const_ckpt.read_bytes()).hexdigest()
            if h1 == h2:
                issues.append("best_model.pt identical to const_tau sibling (retrain required)")
    cell = cfg.get("cell") or {}
    art_dir = cell.get("artifacts_dir") or cfg.get("artifacts_dir")
    if is_random_conn_run_id(run_id) and art_dir:
        if "random_matched" not in str(art_dir):
            issues.append("random_conn run but artifacts_dir is not random_matched")
    canon = canonical_run_dir(run_id, root=nn_root)
    if run_dir.resolve() != canon.resolve():
        issues.append(f"run_dir not canonical: {run_dir} (expected {canon})")
    return issues


def _manifest_coherence(
    run_id: str,
    cfg: dict[str, Any],
    manifest_row: dict[str, Any] | None,
    *,
    nn_root: Path,
) -> list[str]:
    if manifest_row is None:
        return []
    issues: list[str] = []
    for key in _MANIFEST_COMPARE_KEYS:
        if key not in manifest_row:
            continue
        exp = manifest_row[key]
        if exp is None:
            continue
        got: Any
        if key == "cell_type":
            got = (cfg.get("cell") or {}).get("cell_type") or cfg.get("cell_type")
        elif key == "model_type":
            got = cfg.get("model_type")
            fam = str(manifest_row.get("model_family", exp))
            if str(manifest_row.get("phase")) == "ART":
                expected_art = f"artificial_{fam}"
                if str(got) == expected_art:
                    continue
            elif str(got) == str(exp):
                continue
            if got is None:
                continue
            issues.append(f"config {key}={got!r} != manifest {exp!r}")
            continue
        elif key == "phase":
            got = manifest_row.get("phase")
            continue
        else:
            got = cfg.get(key)
        if got is None:
            continue
        if key in ("lr", "grad_clip_max") and isinstance(exp, (int, float)):
            if abs(float(got) - float(exp)) > 1e-9:
                issues.append(f"config {key}={got} != manifest {exp}")
        elif str(got) != str(exp):
            issues.append(f"config {key}={got!r} != manifest {exp!r}")

    try:
        p = int(manifest_row.get("pixels_per_step", manifest_row.get("p", 28)))
        exp_cache = expected_cache_path(run_id, p, root=nn_root)
        if "cache_path" in manifest_row and manifest_row["cache_path"]:
            man_cache = resolve_manifest_path(manifest_row["cache_path"], nn_root=nn_root)
            if man_cache.resolve() != exp_cache.resolve():
                issues.append(f"manifest cache_path {man_cache} != expected {exp_cache}")
        if "output_dir" in manifest_row and manifest_row["output_dir"]:
            man_out = resolve_manifest_path(manifest_row["output_dir"], nn_root=nn_root)
            exp_out = canonical_run_dir(run_id, root=nn_root)
            if man_out.resolve() != exp_out.resolve():
                issues.append(f"manifest output_dir {man_out} != canonical {exp_out}")
    except (ValueError, OSError):
        pass
    return issues


def audit_run(
    run_id: str,
    *,
    root: Path | None = None,
    manifest_row: dict[str, Any] | None = None,
    nn_root: Path | None = None,
) -> AuditResult:
    from nn_model.run_layout import nn_model_root

    base = nn_model_root(nn_root or root)
    run_dir = resolve_run_dir(run_id, root=base)
    group = (
        str(manifest_row["group"])
        if manifest_row and manifest_row.get("group")
        else thesis_group_for_run_id(run_id)
    )
    if group == "unknown" and is_random_conn_run_id(run_id):
        group = "random_conn"

    if run_dir is None:
        issues = ["run directory not found"]
        if manifest_row and manifest_row.get("pending_train"):
            issues.append("pending_train (synthesized manifest row)")
        return AuditResult(
            run_id,
            "pending",
            group=group,
            issues=issues,
        )

    run_dir = run_dir.resolve()
    issues: list[str] = []
    for name in _REQUIRED_FILES:
        if not (run_dir / name).is_file():
            issues.append(f"missing {name}")

    val_acc: float | None = None
    best_epoch: int | None = None
    if (run_dir / "best_meta.json").is_file():
        meta = _read_json(run_dir / "best_meta.json")
        v = meta.get("val_acc", meta.get("best_val_acc"))
        e = meta.get("epoch", meta.get("best_epoch"))
        val_acc = float(v) if v is not None else None
        best_epoch = int(e) if e is not None else None

    cfg: dict[str, Any] = {}
    if (run_dir / "config.json").is_file():
        cfg = _read_json(run_dir / "config.json")
        rid_cfg = str(cfg.get("run_id", run_dir.name))
        if rid_cfg != run_id and run_dir.name != run_id:
            issues.append(f"config run_id={rid_cfg!r} != {run_id!r}")

    if issues:
        return AuditResult(
            run_id,
            "pending",
            val_acc=val_acc,
            best_epoch=best_epoch,
            run_dir=str(run_dir),
            group=group,
            issues=issues,
        )

    if not is_complete(run_dir):
        return AuditResult(
            run_id,
            "pending",
            val_acc=val_acc,
            best_epoch=best_epoch,
            run_dir=str(run_dir),
            group=group,
            issues=["is_complete() failed"],
        )

    trust = _trust_checks(run_id, run_dir, cfg, nn_root=base)
    trust.extend(_manifest_coherence(run_id, cfg, manifest_row, nn_root=base))
    if trust:
        return AuditResult(
            run_id,
            "untrusted",
            val_acc=val_acc,
            best_epoch=best_epoch,
            run_dir=str(run_dir),
            group=group,
            issues=trust,
        )

    return AuditResult(
        run_id,
        "complete",
        val_acc=val_acc,
        best_epoch=best_epoch,
        run_dir=str(run_dir),
        group=group,
    )


def audit_suite(
    run_ids: frozenset[str] | None = None,
    *,
    root: Path | None = None,
    manifest_rows: dict[str, dict[str, Any]] | None = None,
) -> list[AuditResult]:
    from nn_model.run_layout import nn_model_root

    base = nn_model_root(root)
    ids = sorted(run_ids or load_manifest_run_ids(root=base))
    rows = manifest_rows or {}
    return [
        audit_run(rid, root=base, manifest_row=rows.get(rid))
        for rid in ids
    ]
