"""Shared helpers for TFG bio vs artificial comparison notebooks."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

# run_layout is the single source of truth for paths and axis names
_nn_src = Path(__file__).resolve().parents[2] / "src"
if str(_nn_src) not in sys.path:
    sys.path.insert(0, str(_nn_src))
from nn_model.run_layout import (  # noqa: E402
    FINAL_RUN_IDS,
    INPUT_AUGMENT_RUN_IDS,
)
from nn_model.run_layout import (
    axis_from_run_id as _axis_from_run_id,
)
from nn_model.run_layout import (
    pixels_from_run_id as _pixels_from_run_id,
)
from nn_model.run_layout import (
    resolve_run_dir as _layout_resolve_run_dir,
)

MASTER_MANIFEST = "final_h512/master_manifest.json"
THESIS_MANIFEST = "thesis_suite/thesis_manifest.json"
FASHION_MANIFEST = "fashion_h512/manifest.json"
TRAINAUG_MANIFEST = "input_augment_h512_p28/manifest.json"

TRAINAUG_BASELINE_IDS: dict[ModelFamily, dict[str, str]] = {
    "gru": {
        "bio": "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
        "art": "art_gru_H512_p28_B11951",
    },
    "rnn": {
        "bio": "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
        "art": "art_rnn_H512_p28_B10927",
    },
}

TrainAugCondition = Literal["baseline", "noise", "drop"]

ModelFamily = Literal["gru", "rnn"]
TELEMETRY_TOL = 0.0015
PIXELS_PER_IMAGE = 28 * 28

AXIS_ORDER = [
    "baseline",
    "lr_down",
    "lr_up",
    "lambda_half",
    "pool_mean_tail",
    "tau_extracted",
    "output_pc_minus_l4",
]

FAMILY_CONFIG: dict[ModelFamily, dict[str, Any]] = {
    "gru": {
        "title": "GRU-bio vs artificial GRU",
        "cell_type": "gru_bio",
        "bio_prefix": "gru_bio",
        "art_prefix": "art_gru",
        "model_type": "gru",
        "bio_root_name": "gru",
        "manifest_p28": MASTER_MANIFEST,
        "bio_p28_substr": "_p28_",
        "bio_p14_baseline_id": "gru_bio_H512_p14_fixedk_pure_builtin_baseline",
    },
    "rnn": {
        "title": "RNN-full biological vs artificial Elman RNN",
        "cell_type": "rnn_bio_full",
        "bio_prefix": "rnn_bio_full",
        "art_prefix": "art_rnn",
        "model_type": "rnn",
        "bio_root_name": "rnnfull",
        "manifest_p28": MASTER_MANIFEST,
        "bio_p28_substr": "_p28_",
        "bio_p14_baseline_id": "rnn_bio_full_H512_p14_fixedk_pure_builtin_baseline",
    },
}


@dataclass
class StudyPaths:
    root: Path
    parti_root: Path
    artifacts_dir: Path
    tau_json: Path
    grids_dir: Path
    bio_root: Path
    art_root: Path


@dataclass
class StudyContext:
    family: ModelFamily
    cfg: dict[str, Any]
    paths: StudyPaths
    bio_dirs: dict[str, Path] = field(default_factory=dict)
    art_dirs: dict[str, Path] = field(default_factory=dict)
    bio_to_art: dict[str, str] = field(default_factory=dict)
    art_rows: dict[str, dict] = field(default_factory=dict)


def init_paths(notebook_dir: Path | None = None) -> StudyPaths:
    root = (notebook_dir or Path(__file__).resolve().parents[1]).resolve()
    if root.name == "lib":
        root = root.parent
    if root.name == "notebooks":
        root = root.parent
    parti = root.parent
    artifacts = parti / "cortical_v2_prep/artifacts/H512_within_fixedk_pure"
    return StudyPaths(
        root=root,
        parti_root=parti,
        artifacts_dir=artifacts,
        tau_json=parti / "brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json",
        grids_dir=root / "grids",
        bio_root=root / "runs/biological",
        art_root=root / "runs/artificial",
    )


def portable_path(raw: str | Path, paths: StudyPaths) -> Path:
    p = Path(str(raw)).expanduser()
    s = str(p)
    remaps = [
        ("/home/tfg/TFG/PartI/nn_model", str(paths.root)),
        ("/home/andreu-cuina/cortical_inspired_ANN/nn_model", str(paths.root)),
        ("/home/tfg/TFG/PartI/cortical_v2_prep", str(paths.parti_root / "cortical_v2_prep")),
        (
            "/home/andreu-cuina/cortical_inspired_ANN/cortical_v2_prep",
            str(paths.parti_root / "cortical_v2_prep"),
        ),
        (
            "/home/tfg/TFG/PartI/brain_data_extraction",
            str(paths.parti_root / "brain_data_extraction"),
        ),
        (
            "/home/andreu-cuina/cortical_inspired_ANN/brain_data_extraction",
            str(paths.parti_root / "brain_data_extraction"),
        ),
    ]
    for old, new in remaps:
        if s.startswith(old):
            return Path(new + s[len(old) :]).resolve(strict=False)
    return p.resolve(strict=False)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_suite_manifest(paths: StudyPaths) -> Path | None:
    """Prefer thesis_suite manifest; fall back to legacy final_h512."""
    thesis = paths.grids_dir / THESIS_MANIFEST
    if thesis.is_file():
        return thesis
    master = paths.grids_dir / MASTER_MANIFEST
    return master if master.is_file() else None


def load_thesis_or_master_runs(paths: StudyPaths) -> list[dict]:
    manifest = resolve_suite_manifest(paths)
    if manifest is None:
        return []
    runs = load_json(manifest).get("runs", [])

    meta_by_id: dict[str, dict] = {}
    for aux_path in (
        paths.grids_dir / MASTER_MANIFEST,
        paths.grids_dir / "thesis_suite" / "hyperparams.json",
    ):
        if aux_path.is_file():
            for aux_row in load_json(aux_path).get("runs", []):
                rid = str(aux_row.get("run_id", ""))
                if rid:
                    meta_by_id.setdefault(rid, aux_row)

    enriched: list[dict] = []
    for raw in runs:
        row = dict(raw)
        aux = meta_by_id.get(str(row.get("run_id", "")))
        if aux:
            for key in ("linked_bio_run_ids", "solved_trainable", "abs_delta_vs_B"):
                if not row.get(key) and aux.get(key) is not None:
                    row[key] = aux[key]
        enriched.append(row)
    return enriched


def resolve_run_dir(run_id: str, paths: StudyPaths) -> Path | None:
    """Resolve run directory via canonical layout (with old_runs fallback)."""
    return _layout_resolve_run_dir(run_id, root=paths.root)


def discover_bio_runs(
    family: ModelFamily,
    paths: StudyPaths,
    *,
    p: int | None = None,
) -> dict[str, Path]:
    fc = FAMILY_CONFIG[family]
    prefix = fc["bio_prefix"]
    out: dict[str, Path] = {}
    for rid in FINAL_RUN_IDS:
        if not rid.startswith(prefix):
            continue
        if p is not None and _pixels_from_run_id(rid) != p:
            continue
        found = resolve_run_dir(rid, paths)
        if found is not None:
            out[rid] = found
    return out


def discover_art_runs(family: ModelFamily, paths: StudyPaths) -> dict[str, Path]:
    fc = FAMILY_CONFIG[family]
    prefix = fc["art_prefix"]
    out: dict[str, Path] = {}
    for r in load_art_manifests(family, paths):
        rid = str(r["run_id"])
        if not rid.startswith(prefix):
            continue
        found = resolve_run_dir(rid, paths)
        if found is not None:
            out[rid] = found
    return out


def load_fashion_manifest(paths: StudyPaths) -> dict[str, Any]:
    thesis = paths.grids_dir / THESIS_MANIFEST
    if thesis.is_file():
        runs = [r for r in load_json(thesis).get("runs", []) if r.get("group") == "fashion"]
        if runs:
            return {"runs": runs}
    path = paths.grids_dir / FASHION_MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"missing fashion manifest: {path}")
    return load_json(path)


def build_fashion_context(
    family: ModelFamily,
    paths: StudyPaths | None = None,
) -> StudyContext:
    """Fashion-MNIST p28: one bio baseline + one B-matched art run per family."""
    paths = paths or init_paths()
    fc = FAMILY_CONFIG[family]
    manifest = load_fashion_manifest(paths)
    bio_prefix = fc["bio_prefix"]
    art_prefix = fc["art_prefix"]
    model_type = fc["model_type"]

    bio_dirs: dict[str, Path] = {}
    art_dirs: dict[str, Path] = {}
    art_rows: dict[str, dict] = {}
    bio_to_art: dict[str, str] = {}

    for r in manifest.get("runs", []):
        rid = str(r["run_id"])
        phase = str(r.get("phase", ""))
        if phase == "BIO" and rid.startswith(bio_prefix):
            found = _layout_resolve_run_dir(rid, root=paths.root)
            cand = found if found is not None else portable_path(r["output_dir"], paths)
            if (cand / "metrics.csv").is_file() or (cand / "best_model.pt").is_file():
                bio_dirs[rid] = cand
        elif phase == "ART" and rid.startswith(art_prefix) and r.get("model_type") == model_type:
            art_rows[rid] = r
            found = _layout_resolve_run_dir(rid, root=paths.root)
            cand = found if found is not None else portable_path(r["output_dir"], paths)
            if (cand / "metrics.csv").is_file() or (cand / "best_model.pt").is_file():
                art_dirs[rid] = cand
            for bio_id in r.get("linked_bio_run_ids", []):
                bio_to_art[str(bio_id)] = rid

    return StudyContext(
        family=family,
        cfg=fc,
        paths=paths,
        bio_dirs=bio_dirs,
        art_dirs=art_dirs,
        bio_to_art=bio_to_art,
        art_rows=art_rows,
    )


def fashion_pairing_table(ctx: StudyContext) -> pd.DataFrame:
    """Single fair bio↔art row for a Fashion family context."""
    rows = []
    for bio_id, bio_dir in sorted(ctx.bio_dirs.items()):
        art_id = ctx.bio_to_art.get(bio_id)
        if not art_id or art_id not in ctx.art_dirs:
            continue
        art_row = ctx.art_rows[art_id]
        bio_raw = load_json(bio_dir / "config.json")
        bio_audit = audit_metrics(bio_dir, "biological")
        art_audit = audit_metrics(ctx.art_dirs[art_id], "artificial")
        bio_b = bio_b_from_config(bio_raw) or expected_bio_b(bio_id, ctx)
        target_b = art_target_b(art_row)
        art_cfg = load_json(ctx.art_dirs[art_id] / "config.json")
        art_trainable = int(art_cfg.get("baseline_trainable", art_row.get("solved_trainable", 0)))
        delta = int(art_cfg.get("param_match_delta", art_trainable - target_b))
        rows.append(
            {
                "family": ctx.family,
                "bio_run_id": bio_id,
                "art_run_id": art_id,
                "bio_B": bio_b,
                "target_B": target_b,
                "art_H": int(art_row["hidden_size"]),
                "art_trainable": art_trainable,
                "param_match_delta": delta,
                "bio_val_acc": best_val_from_audit(bio_audit),
                "art_val_acc": best_val_from_audit(art_audit),
                "bio_best_epoch": bio_audit["recomputed_epoch"],
                "art_best_epoch": art_audit["recomputed_epoch"],
                "bio_stop": bio_audit.get("stop_reason"),
                "art_stop": art_audit.get("stop_reason"),
            }
        )
    return pd.DataFrame(rows)


def fashion_pairing_tables(paths: StudyPaths | None = None) -> pd.DataFrame:
    """GRU + RNN Fashion fair-pair rows."""
    paths = paths or init_paths()
    parts = [fashion_pairing_table(build_fashion_context(f, paths)) for f in ("gru", "rnn")]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_art_manifests(family: ModelFamily, paths: StudyPaths) -> list[dict]:
    fc = FAMILY_CONFIG[family]
    model_type = fc["model_type"]
    rows: list[dict] = []
    for r in load_thesis_or_master_runs(paths):
        if str(r.get("phase")) != "ART":
            continue
        if r.get("model_type") != model_type and r.get("model_family") != model_type:
            continue
        rows.append(r)
    return rows


def build_study(family: ModelFamily, paths: StudyPaths | None = None) -> StudyContext:
    paths = paths or init_paths()
    fc = FAMILY_CONFIG[family]
    art_manifest = load_art_manifests(family, paths)
    art_rows = {r["run_id"]: r for r in art_manifest}
    bio_to_art: dict[str, str] = {}
    art_dirs: dict[str, Path] = {}

    for r in art_manifest:
        rid = r["run_id"]
        cand = portable_path(r["output_dir"], paths)
        if (cand / "metrics.csv").is_file():
            art_dirs[rid] = cand
        else:
            found = resolve_run_dir(rid, paths)
            if found is not None:
                art_dirs[rid] = found
        for bio_id in r.get("linked_bio_run_ids", []):
            bio_to_art[bio_id] = rid

    discovered = discover_art_runs(family, paths)
    for rid, d in discovered.items():
        if rid in art_rows:
            art_dirs.setdefault(rid, d)

    bio_dirs: dict[str, Path] = {}
    bio_dirs.update(discover_bio_runs(family, paths, p=28))
    bio_dirs.update(discover_bio_runs(family, paths, p=14))

    return StudyContext(
        family=family,
        cfg=fc,
        paths=paths,
        bio_dirs=bio_dirs,
        art_dirs=art_dirs,
        bio_to_art=bio_to_art,
        art_rows=art_rows,
    )


def art_formula(model_type: str, h: int, *, input_dim: int, num_classes: int = 10) -> int:
    if model_type == "rnn":
        input_proj = input_dim * h + h
        rnn_core = 2 * h * h + 2 * h
        readout = num_classes * h + num_classes
        return input_proj + rnn_core + readout
    input_proj = input_dim * h + h
    gru_core = 6 * h * h + 6 * h
    readout = num_classes * h + num_classes
    return input_proj + gru_core + readout


def art_linear_coef(input_dim: int, model_type: str) -> int:
    return input_dim + (13 if model_type == "rnn" else 17)


def verify_art_params(
    model_type: str,
    h: int,
    *,
    input_dim: int,
    paths: StudyPaths,
) -> dict[str, int]:
    import sys

    sys.path.insert(0, str(paths.root / "src"))
    from nn_model.benchmark.param_ledger import ledger_artificial
    from nn_model_artificial.model import BaselineGRUModel, BaselineRNNModel
    from nn_model_artificial.param_match import count_baseline_params

    if model_type == "gru":
        probe = BaselineGRUModel(input_dim, h)
    else:
        probe = BaselineRNNModel(input_dim, h)
    led = ledger_artificial(probe, family=model_type)
    formula = art_formula(model_type, h, input_dim=input_dim)
    counted = count_baseline_params(h, model_type=model_type, input_dim=input_dim)
    return {
        "H": h,
        "input_dim": input_dim,
        "formula": formula,
        "pytorch_trainable": led.trainable,
        "count_baseline_params": counted,
        "gradient_active": led.gradient_active,
    }


def axis_from_run_id(run_id: str) -> str:
    return _axis_from_run_id(run_id)


def normalize_cache_path(path: str | None) -> str:
    if not path:
        return ""
    p = Path(path)
    parts = p.parts
    if "H512_within_fixedk_pure" in parts:
        i = parts.index("H512_within_fixedk_pure")
        return "/".join(parts[i:])
    return p.name


def pixels_from_run_id(run_id: str) -> int:
    return _pixels_from_run_id(run_id)


def protocol_row(run_dir: Path, paradigm: str) -> dict:
    raw = load_json(run_dir / "config.json")
    rid = str(raw.get("run_id", run_dir.name))
    p = int(raw.get("pixels_per_step", raw.get("input_dim", pixels_from_run_id(rid))))
    return {
        "paradigm": paradigm,
        "run_id": rid,
        "axis": axis_from_run_id(rid),
        "p": p,
        "input_dim": int(raw.get("input_dim", p)),
        "seq_len": PIXELS_PER_IMAGE // p,
        "pixels_per_step": p,
        "cache_norm": normalize_cache_path(raw.get("cache_path")),
        "batch_size": raw.get("batch_size"),
        "weight_decay": raw.get("weight_decay"),
        "lr": raw.get("lr"),
        "readout_pool": raw.get("readout_pool"),
        "readout_bins": ",".join(raw.get("readout_bins") or []),
        "seed": raw.get("seed"),
        "finished_at": raw.get("finished_at"),
        "stop_reason": raw.get("stop_reason"),
        "epochs_completed": raw.get("epochs_completed"),
    }


def audit_metrics(run_dir: Path, paradigm: str) -> dict:
    df = pd.read_csv(run_dir / "metrics.csv")
    val = df["val_acc"].astype(float)
    best_idx = val.idxmax()
    recomputed_acc = float(val.loc[best_idx])
    recomputed_epoch = int(df.loc[best_idx, "epoch"])

    raw = load_json(run_dir / "config.json")
    rid = str(raw.get("run_id", run_dir.name))
    meta_path = run_dir / "best_meta.json"
    meta = load_json(meta_path) if meta_path.is_file() else {}
    meta_acc = meta.get("val_acc")
    meta_epoch = meta.get("epoch")
    cfg_acc = raw.get("best_val_acc")

    max_minus_meta = (recomputed_acc - float(meta_acc)) if meta_acc is not None else None
    if meta_acc is not None and abs(recomputed_acc - float(meta_acc)) <= TELEMETRY_TOL:
        status = "ok"
    elif (
        meta_acc is None
        and cfg_acc is not None
        and abs(recomputed_acc - float(cfg_acc)) <= TELEMETRY_TOL
    ):
        status = "ok"
    else:
        status = "check"

    return {
        "paradigm": paradigm,
        "run_id": rid,
        "recomputed_val_acc": recomputed_acc,
        "recomputed_epoch": recomputed_epoch,
        "best_meta_val_acc": meta_acc,
        "best_meta_epoch": meta_epoch,
        "config_val_acc": cfg_acc,
        "max_minus_meta": max_minus_meta,
        "telemetry_status": status,
        "stop_reason": raw.get("stop_reason"),
        "epochs_completed": raw.get("epochs_completed"),
    }


def best_val_from_audit(row: dict) -> float:
    for key in ("config_val_acc", "best_meta_val_acc", "recomputed_val_acc"):
        v = row.get(key)
        if v is not None and v == v:
            return float(v)
    return float(row["recomputed_val_acc"])


def bio_b_from_config(raw: dict) -> int | None:
    pl = raw.get("param_ledger") or {}
    for key in ("gradient_active", "param_B_gradient_active", "reference_target_B"):
        if key in pl:
            return int(pl[key])
        if key in raw:
            return int(raw[key])
    pb = raw.get("param_breakdown") or {}
    if "gradient_active" in pb:
        return int(pb["gradient_active"])
    if "param_B_gradient_active" in raw:
        return int(raw["param_B_gradient_active"])
    return None


def expected_bio_b(run_id: str, ctx: StudyContext) -> int | None:
    """Manifest B for bio run when linked from art pairing."""
    art_id = ctx.bio_to_art.get(run_id)
    if art_id and art_id in ctx.art_rows:
        return art_target_b(ctx.art_rows[art_id])
    return None


def art_target_b(art_row: dict) -> int:
    return int(art_row["reference_target_B"])


def pairing_table(ctx: StudyContext) -> pd.DataFrame:
    rows = []
    for r in ctx.art_rows.values():
        art_id = r["run_id"]
        p = int(r.get("pixels_per_step", pixels_from_run_id(art_id)))
        rows.append(
            {
                "p": p,
                "art_run_id": art_id,
                "target_B": art_target_b(r),
                "art_H": int(r["hidden_size"]),
                "solved_trainable": int(r.get("solved_trainable", 0)),
                "abs_delta_vs_B": int(r.get("abs_delta_vs_B", 0)),
                "linked_bio_count": len(r.get("linked_bio_run_ids", [])),
                "art_dir": str(ctx.art_dirs.get(art_id, "")),
            }
        )
    return pd.DataFrame(rows).sort_values(["p", "target_B"])


def fair_pairing_rows(ctx: StudyContext, *, p: int) -> pd.DataFrame:
    rows = []
    for bio_id, bio_dir in sorted(ctx.bio_dirs.items()):
        if pixels_from_run_id(bio_id) != p:
            continue
        art_id = ctx.bio_to_art.get(bio_id)
        if not art_id or art_id not in ctx.art_dirs:
            continue
        art_row = ctx.art_rows[art_id]
        if int(art_row.get("pixels_per_step", pixels_from_run_id(art_id))) != p:
            continue
        bio_raw = load_json(bio_dir / "config.json")
        bio_audit = audit_metrics(bio_dir, "biological")
        art_audit = audit_metrics(ctx.art_dirs[art_id], "artificial")
        bio_b = bio_b_from_config(bio_raw) or expected_bio_b(bio_id, ctx)
        target_b = art_target_b(art_row)
        rows.append(
            {
                "p": p,
                "axis": axis_from_run_id(bio_id),
                "bio_run_id": bio_id,
                "art_run_id": art_id,
                "bio_B": bio_b,
                "target_B": target_b,
                "art_H": int(art_row["hidden_size"]),
                "bio_val_acc": best_val_from_audit(bio_audit),
                "art_val_acc": best_val_from_audit(art_audit),
                "delta_bio_minus_art": best_val_from_audit(bio_audit)
                - best_val_from_audit(art_audit),
                "bio_best_epoch": bio_audit["recomputed_epoch"],
                "art_best_epoch": art_audit["recomputed_epoch"],
                "bio_stop": bio_audit.get("stop_reason"),
                "art_stop": art_audit.get("stop_reason"),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty and "axis" in df.columns:
        df["axis"] = pd.Categorical(df["axis"], categories=AXIS_ORDER, ordered=True)
        df = df.sort_values(["target_B", "axis"])
    return df


def intra_bio_table(ctx: StudyContext, *, p: int) -> pd.DataFrame:
    rows = []
    for bio_id, bio_dir in sorted(ctx.bio_dirs.items()):
        if pixels_from_run_id(bio_id) != p:
            continue
        raw = load_json(bio_dir / "config.json")
        audit = audit_metrics(bio_dir, "biological")
        rows.append(
            {
                "p": p,
                "axis": axis_from_run_id(bio_id),
                "run_id": bio_id,
                "B": bio_b_from_config(raw),
                "best_val_acc": best_val_from_audit(audit),
                "best_epoch": audit["recomputed_epoch"],
                "epochs_completed": audit.get("epochs_completed"),
                "stop_reason": audit.get("stop_reason"),
                "telemetry_status": audit["telemetry_status"],
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["axis"] = pd.Categorical(df["axis"], categories=AXIS_ORDER, ordered=True)
        df = df.sort_values("axis")
    return df


def _baseline_art_p28_id(ctx: StudyContext) -> str | None:
    """Art p28 run whose linked bios include the p28 builtin baseline."""
    fc = ctx.cfg
    bio_p28 = f"{fc['bio_prefix']}_H512_p28_fixedk_pure_builtin_baseline"
    for art_id, art_row in ctx.art_rows.items():
        if pixels_from_run_id(art_id) != 28:
            continue
        linked = art_row.get("linked_bio_run_ids", [])
        if bio_p28 in linked:
            return art_id
    return None


def delta_pp_table(ctx: StudyContext) -> pd.DataFrame:
    """val_acc(p14) - val_acc(p28) for baseline bio and baseline-matched art."""
    fc = ctx.cfg
    rows = []
    bio_p28 = f"{fc['bio_prefix']}_H512_p28_fixedk_pure_builtin_baseline"
    bio_p14 = fc["bio_p14_baseline_id"]

    art_p14 = ctx.bio_to_art.get(bio_p14) or next(
        (aid for aid in ctx.art_rows if pixels_from_run_id(aid) == 14 and "fashion" not in aid),
        None,
    )

    for paradigm, p28_id, p14_id in [
        ("biological", bio_p28, bio_p14),
        (
            "artificial",
            _baseline_art_p28_id(ctx),
            art_p14,
        ),
    ]:
        if not p28_id or not p14_id:
            continue
        dirs = ctx.bio_dirs if paradigm == "biological" else ctx.art_dirs
        d28, d14 = dirs.get(p28_id), dirs.get(p14_id)
        if d28 is None or d14 is None:
            continue
        v28 = best_val_from_audit(audit_metrics(d28, paradigm))
        v14 = best_val_from_audit(audit_metrics(d14, paradigm))
        rows.append(
            {
                "paradigm": paradigm,
                "run_id_p28": p28_id,
                "run_id_p14": p14_id,
                "val_p28": v28,
                "val_p14": v14,
                "delta_pp": v14 - v28,
            }
        )
    return pd.DataFrame(rows)


def evaluate_test_if_possible(
    run_dir: Path,
    paradigm: str,
    paths: StudyPaths,
) -> dict:
    import sys

    sys.path.insert(0, str(paths.root / "src"))
    ckpt = run_dir / "best_model.pt"
    if not ckpt.is_file():
        return {
            "run_id": run_dir.name,
            "paradigm": paradigm,
            "test_acc": None,
            "error": "no checkpoint",
        }

    try:
        if paradigm == "biological":
            from nn_model_biological.common.eval import (
                evaluate_test_split,
                load_model_from_run,
            )

            model, _cfg, dev, cache, _perm, _meta = load_model_from_run(run_dir, device="cpu")
            out = evaluate_test_split(model, cache, device=dev, batch_size=128)
        else:
            from nn_model_artificial.eval import evaluate_test_split, load_model_from_run

            model, _cfg, dev, cache, _meta = load_model_from_run(run_dir, device="cpu")
            out = evaluate_test_split(model, cache, device=dev, batch_size=128)
        return {
            "run_id": load_json(run_dir / "config.json").get("run_id", run_dir.name),
            "paradigm": paradigm,
            "test_acc": float(out["test_acc"]),
            "error": "",
        }
    except Exception as e:
        return {
            "run_id": load_json(run_dir / "config.json").get("run_id", run_dir.name),
            "paradigm": paradigm,
            "test_acc": None,
            "error": f"{type(e).__name__}: {e}",
        }


@dataclass
class TrainAugStudyContext:
    family: ModelFamily
    paths: StudyPaths
    run_dirs: dict[str, Path]
    manifest_rows: dict[str, dict]


def load_trainaug_manifest(paths: StudyPaths | None = None) -> dict[str, Any]:
    paths = paths or init_paths()
    thesis = paths.grids_dir / THESIS_MANIFEST
    if thesis.is_file():
        runs = [r for r in load_json(thesis).get("runs", []) if r.get("group") == "trainaug"]
        if runs:
            return {"runs": runs}
    path = paths.grids_dir / TRAINAUG_MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"missing trainaug manifest: {path}")
    return load_json(path)


def _trainaug_condition_from_row(r: dict) -> TrainAugCondition:
    rid = str(r["run_id"])
    if "trainaug_noise" in rid:
        return "noise"
    if "trainaug_drop" in rid:
        return "drop"
    return "baseline"


def _resolve_trainaug_dir(run_id: str, r: dict | None, paths: StudyPaths) -> Path | None:
    found = resolve_run_dir(run_id, paths)
    if found is not None:
        return found
    if r is not None and r.get("output_dir"):
        cand = portable_path(str(r["output_dir"]), paths)
        if (cand / "best_model.pt").is_file() or (cand / "metrics.csv").is_file():
            return cand
    return None


def build_trainaug_context(
    family: ModelFamily,
    paths: StudyPaths | None = None,
) -> TrainAugStudyContext:
    """p28 MNIST: baseline + trainaug noise + trainaug drop (bio + art)."""
    paths = paths or init_paths()
    manifest = load_trainaug_manifest(paths)
    fc = FAMILY_CONFIG[family]
    bio_prefix = fc["bio_prefix"]
    art_prefix = fc["art_prefix"]
    model_type = fc["model_type"]

    run_dirs: dict[str, Path] = {}
    manifest_rows: dict[str, dict] = {}

    baseline_ids = TRAINAUG_BASELINE_IDS[family]
    for rid in (baseline_ids["bio"], baseline_ids["art"]):
        d = resolve_run_dir(rid, paths)
        if d is not None:
            run_dirs[rid] = d
            manifest_rows[rid] = {
                "run_id": rid,
                "phase": "BIO" if rid.startswith(bio_prefix) else "ART",
            }

    for r in manifest.get("runs", []):
        rid = str(r["run_id"])
        phase = str(r.get("phase", ""))
        if phase == "BIO" and not rid.startswith(bio_prefix):
            continue
        if phase == "ART" and (not rid.startswith(art_prefix) or r.get("model_type") != model_type):
            continue
        d = _resolve_trainaug_dir(rid, r, paths)
        if d is not None:
            run_dirs[rid] = d
            manifest_rows[rid] = r

    return TrainAugStudyContext(
        family=family,
        paths=paths,
        run_dirs=run_dirs,
        manifest_rows=manifest_rows,
    )


def trainaug_run_ids_for_family(family: ModelFamily) -> list[str]:
    bio_p = FAMILY_CONFIG[family]["bio_prefix"]
    art_p = FAMILY_CONFIG[family]["art_prefix"]
    ids = [
        TRAINAUG_BASELINE_IDS[family]["bio"],
        TRAINAUG_BASELINE_IDS[family]["art"],
    ]
    for rid in sorted(INPUT_AUGMENT_RUN_IDS):
        if rid.startswith(bio_p) or rid.startswith(art_p):
            ids.append(rid)
    return ids


def _trainaug_row_metrics(
    run_id: str,
    run_dir: Path,
    *,
    family: ModelFamily,
    condition: TrainAugCondition,
    paths: StudyPaths,
    eval_test: bool,
    device: str,
) -> dict[str, Any]:
    raw = load_json(run_dir / "config.json")
    paradigm = (
        "biological" if run_id.startswith(FAMILY_CONFIG[family]["bio_prefix"]) else "artificial"
    )
    audit = audit_metrics(run_dir, paradigm)
    val_acc = best_val_from_audit(audit)
    gap = _trainaug_train_val_gap(run_dir)

    ta = raw.get("train_augment")
    row: dict[str, Any] = {
        "family": family,
        "paradigm": paradigm,
        "condition": condition,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "val_acc": val_acc,
        "best_epoch": audit["recomputed_epoch"],
        "stop_reason": raw.get("stop_reason", ""),
        "train_val_gap_last": gap,
        "train_augment": str(ta) if ta else "",
        "lr": raw.get("lr"),
        "seed": raw.get("seed"),
        "test_acc": None,
    }
    if paradigm == "artificial":
        row["target_B"] = raw.get("reference_trainable") or raw.get("param_ledger", {}).get(
            "reference_target_B"
        )
        row["art_H"] = raw.get("hidden_size")
        row["art_trainable"] = raw.get("baseline_trainable")
    else:
        b_b = bio_b_from_config(raw)
        if b_b is None:
            b_b = expected_bio_b(run_id, build_study(family, paths))
        row["bio_B"] = b_b
        row["target_B"] = row["bio_B"]

    if eval_test:
        te = evaluate_test_if_possible(run_dir, paradigm, paths)
        row["test_acc"] = te.get("test_acc")

    return row


def _trainaug_train_val_gap(run_dir: Path) -> float | None:
    df = pd.read_csv(run_dir / "metrics.csv")
    if df.empty:
        return None
    last = df.iloc[-1]
    ta, va = last.get("train_acc"), last.get("val_acc")
    if pd.isna(ta) or pd.isna(va):
        return None
    return float(ta) - float(va)


def trainaug_comparison_table(
    paths: StudyPaths | None = None,
    *,
    eval_test: bool = False,
    device: str = "cpu",
) -> pd.DataFrame:
    """One row per (family, paradigm, condition) for baseline / noise / drop."""
    paths = paths or init_paths()
    rows: list[dict] = []
    baseline_val: dict[tuple[str, str], float] = {}

    for family in ("gru", "rnn"):
        ctx = build_trainaug_context(family, paths)  # type: ignore[arg-type]
        for rid in trainaug_run_ids_for_family(family):  # type: ignore[arg-type]
            if rid not in ctx.run_dirs:
                continue
            if rid in TRAINAUG_BASELINE_IDS[family].values():
                cond: TrainAugCondition = "baseline"
            elif rid in ctx.manifest_rows:
                cond = _trainaug_condition_from_row(ctx.manifest_rows[rid])
            else:
                cond = _trainaug_condition_from_row({"run_id": rid})

            row = _trainaug_row_metrics(
                rid,
                ctx.run_dirs[rid],
                family=family,  # type: ignore[arg-type]
                condition=cond,
                paths=paths,
                eval_test=eval_test,
                device=device,
            )
            rows.append(row)
            if cond == "baseline":
                baseline_val[(family, row["paradigm"])] = float(row["val_acc"])

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    def _delta(r: pd.Series) -> float | None:
        key = (str(r["family"]), str(r["paradigm"]))
        if key not in baseline_val:
            return None
        if r["condition"] == "baseline":
            return 0.0
        return float(r["val_acc"]) - baseline_val[key]

    df["delta_val_vs_baseline"] = df.apply(_delta, axis=1)
    return df


def trainaug_fair_pairs(
    paths: StudyPaths | None = None,
    *,
    eval_test: bool = False,
) -> pd.DataFrame:
    """Bio vs art within the same train condition (baseline / noise / drop)."""
    cmp_df = trainaug_comparison_table(paths, eval_test=eval_test)
    rows: list[dict] = []
    for family in ("gru", "rnn"):
        for cond in ("baseline", "noise", "drop"):
            sub = cmp_df[(cmp_df["family"] == family) & (cmp_df["condition"] == cond)]
            bio = sub[sub["paradigm"] == "biological"]
            art = sub[sub["paradigm"] == "artificial"]
            if bio.empty or art.empty:
                continue
            br, ar = bio.iloc[0], art.iloc[0]
            _default_b = {"gru": 11951, "rnn": 10927}
            bio_b = br.get("bio_B")
            if bio_b is None or (isinstance(bio_b, float) and bio_b != bio_b):
                bio_b = _default_b[family]
            rows.append(
                {
                    "family": family,
                    "condition": cond,
                    "bio_run_id": br["run_id"],
                    "art_run_id": ar["run_id"],
                    "bio_val_acc": br["val_acc"],
                    "art_val_acc": ar["val_acc"],
                    "bio_test_acc": br.get("test_acc"),
                    "art_test_acc": ar.get("test_acc"),
                    "bio_B": int(bio_b),
                    "art_target_B": int(ar.get("target_B") or bio_b),
                    "art_H": ar.get("art_H"),
                    "art_trainable": ar.get("art_trainable"),
                    "delta_art_minus_bio_val": float(ar["val_acc"]) - float(br["val_acc"]),
                }
            )
    return pd.DataFrame(rows)


def eval_test_acc_with_transform(
    run_dir: Path,
    paradigm: str,
    *,
    transform,
    paths: StudyPaths | None = None,
    device: str = "cpu",
    batch_size: int = 128,
    max_batches: int | None = None,
) -> float:
    """Test accuracy with optional input transform (eval-time stress)."""
    import torch

    paths = paths or init_paths()
    sys.path.insert(0, str(paths.root / "src"))
    from nn_model_artificial.data import make_loaders as make_art_loaders
    from nn_model_artificial.device import batch_to_device as art_btd
    from nn_model_biological.common.data import make_loaders as make_bio_loaders
    from nn_model_biological.common.device import batch_to_device as bio_btd

    if paradigm == "biological":
        from nn_model_biological.common.eval import load_model_from_run

        model, _cfg, dev, cache, _perm, _meta = load_model_from_run(run_dir, device=device)
        _, _, test_loader = make_bio_loaders(cache, batch_size=batch_size, device=dev)
        btd = bio_btd
    else:
        from nn_model_artificial.eval import load_model_from_run

        model, _cfg, dev, cache, _meta = load_model_from_run(run_dir, device=device)
        _, _, test_loader = make_art_loaders(cache, batch_size=batch_size, device=dev)
        btd = art_btd

    model.eval()
    correct = 0
    n = 0
    with torch.no_grad():
        for bi, (u, y) in enumerate(test_loader):
            if max_batches is not None and bi >= max_batches:
                break
            u, y = btd(u, y, dev)
            if transform is not None:
                u = transform(u)
            pred = model(u).argmax(1)
            correct += int((pred == y).sum().item())
            n += int(y.shape[0])
    return correct / max(n, 1)


def trainaug_stress_sweep(
    run_dir: Path,
    paradigm: str,
    *,
    stress_kind: Literal["noise", "dropout"],
    levels: tuple[float, ...],
    pixels_per_step: int = 28,
    paths: StudyPaths | None = None,
    device: str = "cpu",
    max_batches: int | None = None,
) -> pd.DataFrame:
    """Eval-time stress on test split."""
    from nn_model.input_augment import apply_gaussian_noise, apply_packet_silence

    paths = paths or init_paths()
    rid = load_json(run_dir / "config.json").get("run_id", run_dir.name)
    records: list[dict] = []
    for level in levels:
        if stress_kind == "noise":
            tr = None if level <= 0 else (lambda u, s=level: apply_gaussian_noise(u, s))
            label = f"sigma={level}"
        else:
            tr = (
                None
                if level <= 0
                else (
                    lambda u, f=level, ps=pixels_per_step: apply_packet_silence(
                        u, f, pixels_per_step=ps
                    )
                )
            )
            label = f"drop_frac={level}"
        acc = eval_test_acc_with_transform(
            run_dir,
            paradigm,
            transform=tr,
            paths=paths,
            device=device,
            max_batches=max_batches,
        )
        records.append(
            {
                "run_id": rid,
                "stress_kind": stress_kind,
                "level": level,
                "level_label": label,
                "test_acc": acc,
            }
        )
    return pd.DataFrame(records)


def _import_temporal_helpers():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import temporal_compare_helpers as tch  # noqa: WPS433

    return tch


def temporal_row_from_run(
    run_dir: Path,
    *,
    family: str,
    paradigm: str,
    label: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Row dict for ``temporal_compare_helpers.eval_temporal_curve``."""
    raw = load_json(run_dir / "config.json")
    rid = str(raw.get("run_id", run_dir.name))
    row: dict[str, Any] = {
        "run_id": rid,
        "run_dir": run_dir,
        "family": family,
        "paradigm": paradigm,
        "lr_variant": "baseline",
        "lr": raw.get("lr"),
        "hidden_size": raw.get("hidden_size"),
        "label": label,
    }
    if extra:
        row.update(extra)
    return row


def eval_prefix_curves_df(
    rows: list[dict[str, Any]],
    cache_path: Path,
    *,
    split: str = "val",
    batch_size: int = 128,
    max_batches: int | None = None,
    device: str = "cuda",
) -> pd.DataFrame:
    """Prefix accuracy after timesteps 1..T (and per-step acc) for each run."""
    tch = _import_temporal_helpers()
    records: list[dict] = []
    for row in rows:
        cr = tch.eval_temporal_curve(
            row,
            cache_path=cache_path,
            split=split,
            batch_size=batch_size,
            max_batches=max_batches,
            device=device,
        )
        for i, t in enumerate(cr.timesteps):
            records.append(
                {
                    "run_id": cr.run_id,
                    "label": cr.label,
                    "family": cr.family,
                    "paradigm": cr.paradigm,
                    "split": split,
                    "timestep": int(t),
                    "prefix_acc": float(cr.prefix_acc[i]),
                    "step_acc": float(cr.step_acc[i]),
                    **{
                        k: v
                        for k, v in row.items()
                        if k in ("condition", "train_condition", "dataset")
                    },
                }
            )
    return pd.DataFrame(records)


def fashion_prefix_curve_rows(paths: StudyPaths | None = None) -> list[dict[str, Any]]:
    """Bio + art Fashion p28 runs for prefix-through-time eval."""
    paths = paths or init_paths()
    cache = paths.artifacts_dir / "pfashion_mnist_cache_p28.pt"
    if not cache.is_file():
        raise FileNotFoundError(f"missing Fashion cache: {cache}")
    rows: list[dict[str, Any]] = []
    for family in ("gru", "rnn"):
        ctx = build_fashion_context(family, paths)  # type: ignore[arg-type]
        for _rid, run_dir in ctx.bio_dirs.items():
            rows.append(
                temporal_row_from_run(
                    run_dir,
                    family=family,
                    paradigm="biological",
                    label=f"bio {family} fashion",
                    extra={"condition": "fashion", "dataset": "fashion_mnist"},
                )
            )
        for _rid, run_dir in ctx.art_dirs.items():
            rows.append(
                temporal_row_from_run(
                    run_dir,
                    family=family,
                    paradigm="artificial",
                    label=f"art {family} fashion",
                    extra={"condition": "fashion", "dataset": "fashion_mnist"},
                )
            )
    return rows


def trainaug_prefix_curve_rows(
    paths: StudyPaths | None = None,
    *,
    conditions: tuple[TrainAugCondition, ...] | None = None,
) -> list[dict[str, Any]]:
    """Baseline + trainaug noise/drop runs (MNIST p28) for prefix-through-time eval."""
    paths = paths or init_paths()
    want = set(conditions or ("baseline", "noise", "drop"))
    rows: list[dict[str, Any]] = []
    for family in ("gru", "rnn"):
        ctx = build_trainaug_context(family, paths)  # type: ignore[arg-type]
        for rid, run_dir in sorted(ctx.run_dirs.items()):
            if rid in TRAINAUG_BASELINE_IDS[family].values():
                cond: TrainAugCondition = "baseline"
            elif "trainaug_noise" in rid:
                cond = "noise"
            elif "trainaug_drop" in rid:
                cond = "drop"
            else:
                continue
            if cond not in want:
                continue
            paradigm = (
                "biological"
                if rid.startswith(FAMILY_CONFIG[family]["bio_prefix"])
                else "artificial"
            )
            rows.append(
                temporal_row_from_run(
                    run_dir,
                    family=family,
                    paradigm=paradigm,
                    label=f"{paradigm[:3]} {family} {cond}",
                    extra={"condition": cond, "train_condition": cond, "dataset": "mnist"},
                )
            )
    return rows


def plot_prefix_accuracy_curves(
    curve_df: pd.DataFrame,
    *,
    title: str,
    hue: str = "label",
    col: str | None = "family",
    y_col: str = "prefix_acc",
    ax=None,
):
    """Line plot: prefix accuracy vs timestep (1..T)."""
    import matplotlib.pyplot as plt

    if curve_df.empty:
        raise ValueError("empty curve_df")
    if ax is None:
        if col and col in curve_df.columns:
            facets = sorted(curve_df[col].unique())
            fig, axes = plt.subplots(1, len(facets), figsize=(6 * len(facets), 4), sharey=True)
            if len(facets) == 1:
                axes = [axes]
            for ax_i, facet in zip(axes, facets, strict=False):
                sub = curve_df[curve_df[col] == facet]
                plot_prefix_accuracy_curves(
                    sub, title=f"{title} — {facet}", hue=hue, col=None, y_col=y_col, ax=ax_i
                )
            fig.suptitle(title)
            fig.tight_layout()
            return fig, axes
        fig, ax = plt.subplots(figsize=(8, 4))

    for name, g in curve_df.groupby(hue):
        g = g.sort_values("timestep")
        ax.plot(g["timestep"], g[y_col], marker="o", markersize=3, label=str(name))
    ax.set_xlabel("timestep t (pixels 1..t seen)")
    ax.set_ylabel("prefix accuracy")
    ax.set_title(title)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    return ax
