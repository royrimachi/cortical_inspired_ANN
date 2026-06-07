"""Canonical path layout for final H512 BIO/ART runs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

BioFamily = Literal["gru", "rnnfull", "rnn"]
ArtFamily = Literal["gru", "rnn"]

P28_AXES = (
    "baseline",
    "lr_down",
    "lr_up",
    "lambda_half",
    "pool_mean_tail",
    "tau_extracted",
    "output_pc_minus_l4",
)

RANDOM_ABLATION_RUN_IDS: frozenset[str] = frozenset(
    {
        "gru_bio_H512_p28_random_conn_builtin_baseline",
        "gru_bio_H512_p28_random_conn_builtin_baseline_const_tau",
        "rnn_bio_full_H512_p28_random_conn_builtin_baseline",
        "rnn_bio_full_H512_p28_random_conn_builtin_baseline_const_tau",
    }
)

FASHION_RUN_IDS: frozenset[str] = frozenset(
    {
        "gru_bio_H512_p28_fashion_fixedk_pure_builtin_baseline",
        "rnn_bio_full_H512_p28_fashion_fixedk_pure_builtin_baseline",
        "art_gru_H512_p28_fashion_B11951",
        "art_rnn_H512_p28_fashion_B10927",
    }
)

FASHION_P14_RUN_IDS: frozenset[str] = frozenset(
    {
        "gru_bio_H512_p14_fashion_fixedk_pure_builtin_baseline",
        "rnn_bio_full_H512_p14_fashion_fixedk_pure_builtin_baseline",
        "art_gru_H512_p14_fashion_B8871",
        "art_rnn_H512_p14_fashion_B7847",
    }
)

ALL_FASHION_RUN_IDS: frozenset[str] = FASHION_RUN_IDS | FASHION_P14_RUN_IDS

INPUT_AUGMENT_RUN_IDS: frozenset[str] = frozenset(
    {
        "gru_bio_H512_p28_trainaug_noise020",
        "rnn_bio_full_H512_p28_trainaug_noise020",
        "art_gru_H512_p28_trainaug_noise020_B11951",
        "art_rnn_H512_p28_trainaug_noise020_B10927",
        "gru_bio_H512_p28_trainaug_drop020",
        "rnn_bio_full_H512_p28_trainaug_drop020",
        "art_gru_H512_p28_trainaug_drop020_B11951",
        "art_rnn_H512_p28_trainaug_drop020_B10927",
    }
)

ELMAN_PC_RUN_IDS: frozenset[str] = frozenset(
    {
        "rnn_bio_H512_p28_fixedk_pure_builtin_baseline",
    }
)

VARIANT_RUN_IDS: frozenset[str] = frozenset(
    {
        "gru_bio_H512_p28_fixedk_pure_builtin_baseline_no_dale_plastic",
        "gru_bio_H512_p28_fixedk_pure_builtin_baseline_shared_weff",
    }
)

FINAL_RUN_IDS: frozenset[str] = frozenset(
    {
        # gru bio p28
        "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
        "gru_bio_H512_p28_fixedk_pure_builtin_lr_down",
        "gru_bio_H512_p28_fixedk_pure_builtin_lr_up",
        "gru_bio_H512_p28_fixedk_pure_builtin_lambda_half",
        "gru_bio_H512_p28_fixedk_pure_builtin_pool_mean_tail",
        "gru_bio_H512_p28_fixedk_pure_extracted_tau_extracted",
        "gru_bio_H512_p28_fixedk_pure_builtin_output_pc_minus_l4",
        # rnn bio p28
        "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
        "rnn_bio_full_H512_p28_fixedk_pure_builtin_lr_down",
        "rnn_bio_full_H512_p28_fixedk_pure_builtin_lr_up",
        "rnn_bio_full_H512_p28_fixedk_pure_builtin_lambda_half",
        "rnn_bio_full_H512_p28_fixedk_pure_builtin_pool_mean_tail",
        "rnn_bio_full_H512_p28_fixedk_pure_extracted_tau_extracted",
        "rnn_bio_full_H512_p28_fixedk_pure_builtin_output_pc_minus_l4",
        # bio p14
        "gru_bio_H512_p14_fixedk_pure_builtin_baseline",
        "rnn_bio_full_H512_p14_fixedk_pure_builtin_baseline",
        # art
        "art_gru_H512_p28_B11951",
        "art_gru_H512_p28_B13141",
        "art_gru_H512_p14_B8871",
        "art_rnn_H512_p28_B10927",
        "art_rnn_H512_p28_B12117",
        "art_rnn_H512_p14_B7847",
    }
)

THESIS_SUITE_RUN_IDS = (
    FINAL_RUN_IDS
    | ALL_FASHION_RUN_IDS
    | INPUT_AUGMENT_RUN_IDS
    | RANDOM_ABLATION_RUN_IDS
    | ELMAN_PC_RUN_IDS
    | VARIANT_RUN_IDS
)

THESIS_SUITE_GROUPS = {
    "final": FINAL_RUN_IDS,
    "fashion": ALL_FASHION_RUN_IDS,
    "trainaug": INPUT_AUGMENT_RUN_IDS,
    "random_conn": RANDOM_ABLATION_RUN_IDS,
    "elman_pc": ELMAN_PC_RUN_IDS,
    "variants": VARIANT_RUN_IDS,
}


def thesis_group_for_run_id(run_id: str) -> str:
    for name, ids in THESIS_SUITE_GROUPS.items():
        if run_id in ids:
            return name
    return "unknown"


_B_RE = re.compile(r"_B(\d+)(?:_|$)")


def nn_model_root(root: Path | None = None) -> Path:
    if root is not None:
        return root.resolve()
    return Path(__file__).resolve().parents[2]


def runs_root(root: Path | None = None) -> Path:
    return nn_model_root(root) / "runs"


def old_runs_root(root: Path | None = None) -> Path:
    return runs_root(root) / "old_runs"


def axis_from_run_id(run_id: str) -> str:
    if run_id.endswith("_const_tau") and "random_conn" in run_id:
        return "random_conn_baseline"
    patterns = [
        ("no_dale_plastic", "variant_no_dale_plastic"),
        ("shared_weff", "variant_shared_weff"),
        ("output_pc_minus_l4", "output_pc_minus_l4"),
        ("pool_mean_tail", "pool_mean_tail"),
        ("lambda_half", "lambda_half"),
        ("extracted_tau_extracted", "tau_extracted"),
        ("lr_down", "lr_down"),
        ("lr_up", "lr_up"),
        ("random_conn_builtin_baseline", "random_conn_baseline"),
        ("builtin_baseline", "baseline"),
        ("fashion_fixedk_pure_builtin_baseline", "fashion_baseline"),
        ("trainaug_noise", "trainaug_noise"),
        ("trainaug_drop", "trainaug_drop"),
        ("p14_fixedk", "baseline"),
    ]
    for needle, axis in patterns:
        if needle in run_id:
            return axis
    return "unknown"


def pixels_from_run_id(run_id: str) -> int:
    if "_p14_" in run_id:
        return 14
    if "_p16_" in run_id:
        return 16
    return 28


def is_bio_thesis_run_id(run_id: str) -> bool:
    if run_id.startswith("gru_bio"):
        return True
    if "rnn_bio_full" in run_id:
        return True
    if "rnn_bio" in run_id:
        return True
    return False


def bio_family_from_run_id(run_id: str) -> BioFamily:
    if run_id.startswith("gru_bio"):
        return "gru"
    if "rnn_bio_full" in run_id:
        return "rnnfull"
    if "rnn_bio" in run_id:
        return "rnn"
    raise ValueError(f"not a bio run_id: {run_id}")


def art_family_from_run_id(run_id: str) -> ArtFamily:
    if run_id.startswith("art_gru"):
        return "gru"
    if run_id.startswith("art_rnn"):
        return "rnn"
    raise ValueError(f"not an art run_id: {run_id}")


def art_target_b_from_run_id(run_id: str) -> int:
    m = _B_RE.search(run_id)
    if not m:
        raise ValueError(f"cannot parse B from art run_id: {run_id}")
    return int(m.group(1))


def is_fashion_run_id(run_id: str) -> bool:
    return run_id in ALL_FASHION_RUN_IDS or "_fashion_" in run_id


def is_trainaug_run_id(run_id: str) -> bool:
    return run_id in INPUT_AUGMENT_RUN_IDS or "_trainaug_" in run_id


def bio_fashion_run_dir(
    family: BioFamily,
    p: int,
    run_id: str,
    *,
    root: Path | None = None,
) -> Path:
    return (
        runs_root(root)
        / "biological"
        / family
        / "H512"
        / f"p{p}"
        / "fashion"
        / "baseline"
        / run_id
    )


def art_fashion_run_dir(
    family: ArtFamily,
    p: int,
    target_b: int,
    run_id: str,
    *,
    root: Path | None = None,
) -> Path:
    return (
        runs_root(root)
        / "artificial"
        / family
        / "H512"
        / f"p{p}"
        / "fashion"
        / str(target_b)
        / run_id
    )


def bio_run_dir(
    family: BioFamily,
    p: int,
    axis_change: str,
    run_id: str,
    *,
    root: Path | None = None,
) -> Path:
    return (
        runs_root(root)
        / "biological"
        / family
        / "H512"
        / f"p{p}"
        / axis_change
        / run_id
    )


def art_run_dir(
    family: ArtFamily,
    p: int,
    target_b: int,
    run_id: str,
    *,
    root: Path | None = None,
) -> Path:
    return (
        runs_root(root)
        / "artificial"
        / family
        / "H512"
        / f"p{p}"
        / str(target_b)
        / run_id
    )


def canonical_run_dir(run_id: str, *, root: Path | None = None) -> Path:
    p = pixels_from_run_id(run_id)
    if is_fashion_run_id(run_id):
        if is_bio_thesis_run_id(run_id):
            family = bio_family_from_run_id(run_id)
            return bio_fashion_run_dir(family, p, run_id, root=root)
        if run_id.startswith(("art_gru", "art_rnn")):
            family = art_family_from_run_id(run_id)
            return art_fashion_run_dir(family, p, art_target_b_from_run_id(run_id), run_id, root=root)
    if is_bio_thesis_run_id(run_id):
        family = bio_family_from_run_id(run_id)
        return bio_run_dir(family, p, axis_from_run_id(run_id), run_id, root=root)
    if run_id.startswith(("art_gru", "art_rnn")):
        family = art_family_from_run_id(run_id)
        return art_run_dir(family, p, art_target_b_from_run_id(run_id), run_id, root=root)
    raise ValueError(f"unknown run_id: {run_id}")


def is_complete(run_dir: Path, *, require_checkpoint: bool = True) -> bool:
    if not run_dir.is_dir():
        return False
    if not (run_dir / "metrics.csv").is_file():
        return False
    if not (run_dir / "best_meta.json").is_file():
        return False
    if require_checkpoint and not (run_dir / "best_model.pt").is_file():
        return False
    return True


def _find_by_config(run_id: str, search_root: Path) -> Path | None:
    if not search_root.is_dir():
        return None
    for cfg in search_root.rglob("config.json"):
        if cfg.parent.name == run_id:
            return cfg.parent.resolve()
    for cfg in search_root.rglob("config.json"):
        try:
            raw = json.loads(cfg.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        rid = str(raw.get("run_id", cfg.parent.name))
        if rid == run_id:
            return cfg.parent.resolve()
    return None


def resolve_run_dir(run_id: str, *, root: Path | None = None) -> Path | None:
    """Folder name match first, then canonical path, then config run_id under runs/."""
    rr = runs_root(root)
    found = _find_by_config(run_id, rr)
    if found is not None:
        return found

    canon = canonical_run_dir(run_id, root=root)
    if is_complete(canon, require_checkpoint=False) or (canon / "metrics.csv").is_file():
        return canon.resolve()
    if canon.is_dir():
        return canon.resolve()

    old = old_runs_root(root)
    return _find_by_config(run_id, old)


def is_random_conn_run_id(run_id: str) -> bool:
    return run_id in RANDOM_ABLATION_RUN_IDS or (
        "random_conn" in run_id and run_id.startswith(("gru_bio", "rnn_bio_full"))
    )


def load_manifest_run_ids(*, root: Path | None = None) -> frozenset[str]:
    """Run IDs from thesis_manifest.json if present, else THESIS_SUITE_RUN_IDS."""
    manifest = nn_model_root(root) / "grids" / "thesis_suite" / "thesis_manifest.json"
    if not manifest.is_file():
        return THESIS_SUITE_RUN_IDS
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    return frozenset(str(r["run_id"]) for r in payload.get("runs", []))


def discover_final_runs(*, root: Path | None = None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for rid in sorted(FINAL_RUN_IDS):
        d = resolve_run_dir(rid, root=root)
        if d is not None:
            out[rid] = d
    return out


def artifacts_dir(root: Path | None = None) -> Path:
    return (
        nn_model_root(root).parent
        / "cortical_v2_prep"
        / "artifacts"
        / "H512_within_fixedk_pure"
    )


def artifacts_dir_random_matched(root: Path | None = None) -> Path:
    return (
        nn_model_root(root).parent
        / "cortical_v2_prep"
        / "artifacts"
        / "H512_within_fixedk_random_matched"
    )


def cache_path(p: int, root: Path | None = None) -> Path:
    return artifacts_dir(root) / f"pmnist_cache_p{p}.pt"


def fashion_cache_path(p: int, root: Path | None = None) -> Path:
    return artifacts_dir(root) / f"pfashion_mnist_cache_p{p}.pt"


def resolve_eval_cache_path(
    run_id: str,
    pixels_per_step: int,
    configured: Path | str | None,
    *,
    root: Path | None = None,
) -> Path:
    """Cache file for eval/test (must match the cache used at training time)."""
    p = int(pixels_per_step)
    if configured is not None:
        path = Path(configured).expanduser().resolve()
        if path.is_file():
            return path
    if is_fashion_run_id(run_id):
        fashion = fashion_cache_path(p, root=root)
        if fashion.is_file():
            return fashion.resolve()
    default = cache_path(p, root=root)
    if default.is_file():
        return default.resolve()
    raise FileNotFoundError(
        f"No cache for run_id={run_id!r} p={p}: "
        f"fashion={fashion_cache_path(p, root=root)}, default={default}"
    )
