#!/usr/bin/env python3
"""Generate tables and figures for docs/h512_progress_report.tex."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
NOTEBOOK_LIB = ROOT / "notebooks" / "lib"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(NOTEBOOK_LIB))
sys.path.insert(0, str(ROOT / "src"))

import tfg_compare as tc  # noqa: E402
from nn_model.run_layout import FINAL_RUN_IDS, is_complete, resolve_run_dir  # noqa: E402

GEN_DIR = ROOT / "docs" / "generated" / "h512_progress"
FIG_DIR = ROOT / "docs" / "figures" / "h512_progress"
MASTER_MANIFEST = ROOT / "grids" / "final_h512" / "master_manifest.json"
SOURCE_MANIFEST = ROOT / "grids" / "old_grids" / "sources" / "final_h512_run_manifest.json"
PIXELS_PER_IMAGE = 28 * 28

_MANIFEST_BY_ID: dict[str, dict] | None = None
_SOURCE_BY_ID: dict[str, dict] | None = None


def _load_lookups() -> None:
    global _MANIFEST_BY_ID, _SOURCE_BY_ID
    if _MANIFEST_BY_ID is not None:
        return
    _MANIFEST_BY_ID = {
        str(r["run_id"]): r for r in json.loads(MASTER_MANIFEST.read_text(encoding="utf-8"))["runs"]
    }
    src = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    _SOURCE_BY_ID = {}
    for raw in src.get("bio_runs", []) + src.get("art_runs", []):
        _SOURCE_BY_ID[str(raw["run_id"])] = raw
    for extra in (
        ROOT / "grids" / "old_grids" / "p14_baseline_split" / "pc1_manifest.json",
        ROOT / "grids" / "old_grids" / "p14_baseline_split" / "pc2_manifest.json",
        ROOT / "grids" / "old_grids" / "sources" / "final_h512_art_pc1_p14_manifest.json",
        ROOT / "grids" / "thesis_suite" / "thesis_manifest.json",
    ):
        if not extra.is_file():
            continue
        for raw in json.loads(extra.read_text(encoding="utf-8")).get("runs", []):
            rid = str(raw["run_id"])
            _SOURCE_BY_ID.setdefault(rid, raw)


def _bio_trainable_from_breakdown(pb: dict) -> int | None:
    if not pb:
        return None
    if "plasticity_gradient_active" in pb:
        return int(pb["plasticity_gradient_active"])
    keys = (
        "plasticity_r_pv",
        "plasticity_z_sst",
        "plasticity_z_vip",
        "plasticity_h_pc",
        "plasticity_mask_slots_3x_nnz",
        "gate_biases",
        "thalamic_active",
        "readout",
    )
    if any(k in pb for k in keys):
        # gru_bio runbook: plastic gates + 3H (mask slots) + thalamic + readout
        if "plasticity_r_pv" in pb:
            return int(
                pb.get("plasticity_r_pv", 0)
                + pb.get("plasticity_z_sst", 0)
                + pb.get("plasticity_z_vip", 0)
                + pb.get("plasticity_h_pc", 0)
                + pb.get("plasticity_mask_slots_3x_nnz", 0)
                + pb.get("thalamic_active", 0)
                + pb.get("readout", 0)
            )
        # rnn_bio_full
        if "plastic_rec_active" in pb:
            return int(
                pb.get("plastic_rec_active", 0)
                + pb.get("gate_biases", 0)
                + pb.get("thalamic_active", 0)
                + pb.get("readout", 0)
            )
    return None


def _bio_trainable_from_ledger(raw: dict) -> int:
    from nn_model.benchmark.param_ledger import ledger_cortical
    from nn_model_biological.common.task_model import PMNISTBioModel
    from nn_model_biological.config import BioCellConfig, BioModelConfig

    cell = raw.get("cell") or {}
    artifacts = _portable_artifacts(
        raw.get("artifacts_dir") or cell.get("artifacts_dir") or artifacts_dir_fallback()
    )
    p = int(raw.get("pixels_per_step", raw.get("input_dim", 28)))
    readout_bins = tuple(raw.get("readout_bins", ("L6_PC", "L5_PC")))
    cell_type = str(raw.get("cell_type") or cell.get("cell_type", "gru_bio"))
    cfg = BioModelConfig(
        cell=BioCellConfig(cell_type=cell_type, artifacts_dir=artifacts),  # type: ignore[arg-type]
        input_dim=p,
        pixels_per_step=p,
        readout_bins=readout_bins,
        thalamic_targets=tuple(
            raw.get("thalamic_targets", raw.get("input_bins", ("L4_PC", "L6_PC")))
        ),
    )
    model = PMNISTBioModel.from_artifacts(artifacts, cfg, device="cpu")
    return int(ledger_cortical(model).gradient_active)


def artifacts_dir_fallback() -> Path:
    return (ROOT.parent / "cortical_v2_prep" / "artifacts" / "H512_within_fixedk_pure").resolve()


def _portable_artifacts(path: str | Path) -> Path:
    p = Path(str(path)).expanduser()
    s = str(p)
    prep = str((ROOT.parent / "cortical_v2_prep").resolve())
    for old in (
        "/home/tfg/TFG/PartI/cortical_v2_prep",
        "/home/andreu-cuina/cortical_inspired_ANN/cortical_v2_prep",
    ):
        if s.startswith(old):
            return Path(prep + s[len(old) :]).resolve()
    return p.resolve(strict=False)


def _art_trainable_from_formula(run_id: str, row: dict) -> int:
    model_type = str(row.get("model_type", "gru"))
    p = int(row.get("pixels_per_step", row.get("p", 28)))
    h = int(row["hidden_size"])
    return int(tc.art_formula(model_type, h, input_dim=p))


def trainable_for_run(run_id: str, run_dir: Path | None = None) -> int:
    """Resolve trainable parameter count: config -> source manifest -> formula."""
    _load_lookups()
    assert _MANIFEST_BY_ID is not None and _SOURCE_BY_ID is not None

    raw: dict = {}
    if run_dir is not None and (run_dir / "config.json").is_file():
        raw = tc.load_json(run_dir / "config.json")

    if run_id.startswith(("gru_bio", "rnn_bio_full")):
        for key in ("param_B_gradient_active",):
            if key in raw:
                return int(raw[key])
        pl = raw.get("param_ledger") or {}
        if "gradient_active" in pl:
            return int(pl["gradient_active"])
        b = tc.bio_b_from_config(raw)
        if b is not None:
            return int(b)
        pb = raw.get("param_breakdown") or {}
        v = _bio_trainable_from_breakdown(pb)
        if v is not None:
            return v
        src = _SOURCE_BY_ID.get(run_id, {})
        if "param_B_gradient_active" in src:
            return int(src["param_B_gradient_active"])
        v = _bio_trainable_from_breakdown(src.get("param_breakdown") or {})
        if v is not None:
            return v
        # Live ledger from config (p14 runs often lack stored B)
        cfg_raw = raw if raw else {**src, **_MANIFEST_BY_ID.get(run_id, {})}
        if cfg_raw.get("cell_type") or cfg_raw.get("readout_bins"):
            try:
                return _bio_trainable_from_ledger(cfg_raw)
            except Exception as exc:
                raise ValueError(f"cannot resolve bio trainable for {run_id}: {exc}") from exc
        raise ValueError(f"cannot resolve bio trainable for {run_id}")

    # artificial
    if raw.get("baseline_trainable") and int(raw["baseline_trainable"]) > 0:
        return int(raw["baseline_trainable"])
    mrow = _MANIFEST_BY_ID.get(run_id, {})
    if "solved_trainable" in mrow and int(mrow["solved_trainable"]) > 0:
        return int(mrow["solved_trainable"])
    src = _SOURCE_BY_ID.get(run_id, mrow)
    if "solved_trainable" in src and int(src["solved_trainable"]) > 0:
        return int(src["solved_trainable"])
    raw_model_type = str(raw.get("model_type", "")).removeprefix("artificial_")
    model_type = str(src.get("model_type") or mrow.get("model_type") or raw_model_type or "gru")
    p = int(
        src.get("pixels_per_step")
        or mrow.get("p")
        or raw.get("pixels_per_step")
        or raw.get("input_dim")
        or 28
    )
    h = int(src.get("hidden_size") or mrow.get("hidden_size") or raw.get("hidden_size") or 0)
    if run_dir and run_dir.is_dir() and h > 0:
        paths = tc.init_paths(ROOT)
        v = tc.verify_art_params(model_type, h, input_dim=p, paths=paths)
        return int(v["gradient_active"])
    merged = {
        **raw,
        **mrow,
        **src,
        "model_type": model_type,
        "pixels_per_step": p,
        **({"hidden_size": h} if h > 0 else {}),
    }
    return _art_trainable_from_formula(run_id, merged)


def _variation_label(run_id: str, row: dict) -> str:
    if row.get("phase") == "BIO":
        return str(row.get("axis_change") or tc.axis_from_run_id(run_id))
    tb = int(row.get("reference_target_B", 0))
    return f"matched control (target {tb})"


def _regime_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "p": 28,
                "T": PIXELS_PER_IMAGE // 28,
                "Role": "Nominal (7 bio axis sweeps + matched art)",
            },
            {"p": 14, "T": PIXELS_PER_IMAGE // 14, "Role": "Temporal stress (baseline only)"},
        ]
    )


def _variations_trainable_table(paths: tc.StudyPaths) -> pd.DataFrame:
    _load_lookups()
    assert _MANIFEST_BY_ID is not None
    rows: list[dict] = []
    for rid in sorted(FINAL_RUN_IDS):
        mrow = _MANIFEST_BY_ID[rid]
        run_dir = resolve_run_dir(rid, root=ROOT)
        p = int(mrow.get("p", mrow.get("pixels_per_step", tc.pixels_from_run_id(rid))))
        t_steps = PIXELS_PER_IMAGE // p
        trainable = trainable_for_run(rid, run_dir)
        phase = str(mrow.get("phase", "BIO"))
        family = "GRU" if "gru" in rid else "RNN"
        paradigm = "Biological" if phase == "BIO" else "Dense artificial"
        var = _variation_label(rid, mrow)
        notes = ""
        if phase == "BIO":
            pool = str(mrow.get("readout_pool", "last"))
            notes = f"readout={pool}"
        else:
            notes = f"H={mrow.get('hidden_size')}"
        rows.append(
            {
                "Family": family,
                "Paradigm": paradigm,
                "Variation": var,
                "p": p,
                "T": t_steps,
                "Trainable": trainable,
                "Notes": notes,
            }
        )
    df = pd.DataFrame(rows)
    order = {"GRU": 0, "RNN": 1}
    df["_fo"] = df["Family"].map(order)
    df = df.sort_values(["_fo", "Paradigm", "p", "Variation"]).drop(columns=["_fo"])
    if df["Trainable"].isna().any():
        raise ValueError("NaN trainable counts in variations table")
    return df


def _match_groups_table() -> pd.DataFrame:
    _load_lookups()
    assert _MANIFEST_BY_ID is not None
    rows: list[dict] = []
    for rid, mrow in sorted(_MANIFEST_BY_ID.items()):
        if mrow.get("phase") != "ART" or int(mrow.get("p", 28)) != 28:
            continue
        family = "GRU" if "gru" in rid else "RNN"
        trainable = trainable_for_run(rid, resolve_run_dir(rid, root=ROOT))
        linked = mrow.get("linked_bio_run_ids", [])
        axes = [tc.axis_from_run_id(b) for b in linked]
        rows.append(
            {
                "Family": family,
                "Art control": rid.split("_")[-1] if "B" in rid else rid,
                "Trainable": trainable,
                "Bio variations (p=28)": ", ".join(axes),
            }
        )
    return pd.DataFrame(rows)


def _count_complete() -> int:
    n = 0
    for rid in FINAL_RUN_IDS:
        d = resolve_run_dir(rid, root=ROOT)
        if d is not None and is_complete(d):
            n += 1
    return n


def _df_to_tex(df: pd.DataFrame, path: Path) -> None:
    if df.empty:
        path.write_text("% empty\n", encoding="utf-8")
        return
    latex = df.to_latex(index=False, escape=True, float_format="%.4f")
    path.write_text(f"% auto-generated\n{latex}\n", encoding="utf-8")


def _fair_df_external(ctx: tc.StudyContext, *, p: int) -> pd.DataFrame:
    raw = tc.fair_pairing_rows(ctx, p=p)
    if raw.empty:
        return raw
    rows = []
    for _, r in raw.iterrows():
        bio_id = str(r["bio_run_id"])
        art_id = str(r["art_run_id"])
        bio_dir = ctx.bio_dirs.get(bio_id)
        art_dir = ctx.art_dirs.get(art_id)
        tb = trainable_for_run(bio_id, bio_dir)
        ta = trainable_for_run(art_id, art_dir)
        rows.append(
            {
                "variation": str(r["axis"]),
                "trainable_bio": tb,
                "trainable_art": ta,
                "val_bio": float(r["bio_val_acc"]),
                "val_art": float(r["art_val_acc"]),
                "delta": float(r["delta_bio_minus_art"]),
            }
        )
    df = pd.DataFrame(rows)
    if "variation" in df.columns:
        df["variation"] = pd.Categorical(df["variation"], categories=tc.AXIS_ORDER, ordered=True)
        df = df.sort_values("variation")
    return df


def _fair_table_with_highlight(df: pd.DataFrame, path: Path) -> None:
    cols = [
        ("variation", "Variation"),
        ("trainable_bio", "Bio trainable"),
        ("trainable_art", "Art trainable"),
        ("val_bio", "Bio val"),
        ("val_art", "Art val"),
        ("delta", "Delta (bio-art)"),
    ]
    lines = ["% auto-generated", "\\begin{tabular}{lrrrrr}", "\\toprule"]
    header = " & ".join(c[1] for c in cols) + " \\\\"
    lines.append(header)
    lines.append("\\midrule")
    for _, row in df.iterrows():
        prefix = ""
        if float(row["delta"]) > 0:
            prefix = "\\rowcolor{green!15}"
        cells = []
        for key, _ in cols:
            v = row[key]
            if key == "variation":
                cells.append(str(v).replace("_", r"\_"))
            elif key == "delta":
                cells.append(f"{float(v):.4f}")
            elif "val" in key:
                cells.append(f"{float(v):.4f}")
            else:
                cells.append(str(int(v)))
        lines.append(prefix + " & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rename_fair_p14(df: pd.DataFrame, ctx: tc.StudyContext) -> pd.DataFrame:
    if df.empty:
        return df
    rows = []
    for _, r in df.iterrows():
        bio_id = str(r["bio_run_id"])
        art_id = str(r["art_run_id"])
        rows.append(
            {
                "Variation": str(r["axis"]),
                "Bio trainable": trainable_for_run(bio_id, ctx.bio_dirs.get(bio_id)),
                "Art trainable": trainable_for_run(art_id, ctx.art_dirs.get(art_id)),
                "Bio val": float(r["bio_val_acc"]),
                "Art val": float(r["art_val_acc"]),
                r"$\Delta$ (bio$-$art)": float(r["delta_bio_minus_art"]),
            }
        )
    return pd.DataFrame(rows)


def _rename_delta_pp(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.rename(
        columns={
            "paradigm": "Paradigm",
            "val_p28": "Val @ p=28",
            "val_p14": "Val @ p=14",
            "delta_pp": "Delta stress (p14-p28)",
        }
    )[["Paradigm", "Val @ p=28", "Val @ p=14", "Delta stress (p14-p28)"]]


def _plot_p28_axes(ctx: tc.StudyContext, family: str, out_path: Path) -> None:
    plot_rows = []
    for rid, d in ctx.bio_dirs.items():
        if rid not in FINAL_RUN_IDS or tc.pixels_from_run_id(rid) != 28:
            continue
        a = tc.audit_metrics(d, "biological")
        plot_rows.append(
            {
                "axis": tc.axis_from_run_id(rid),
                "paradigm": "biological",
                "val_acc": tc.best_val_from_audit(a),
            }
        )
    for rid, d in ctx.art_dirs.items():
        if rid not in FINAL_RUN_IDS or tc.pixels_from_run_id(rid) != 28:
            continue
        ta = trainable_for_run(rid, d)
        a = tc.audit_metrics(d, "artificial")
        plot_rows.append(
            {
                "axis": f"art ({ta:,})".replace(",", ""),
                "paradigm": "artificial",
                "val_acc": tc.best_val_from_audit(a),
            }
        )
    plot_df = pd.DataFrame(plot_rows)
    if plot_df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    bio_df = plot_df[plot_df["paradigm"] == "biological"].copy()
    order = [a for a in tc.AXIS_ORDER if a in set(bio_df["axis"])]
    bio_df["_ord"] = bio_df["axis"].map({a: i for i, a in enumerate(order)})
    bio_df = bio_df.sort_values("_ord")
    ax.bar(
        bio_df["axis"].tolist(), bio_df["val_acc"], alpha=0.85, color="#4c72b0", label="biological"
    )
    for _, r in plot_df[plot_df["paradigm"] == "artificial"].iterrows():
        ax.axhline(r["val_acc"], linestyle="--", alpha=0.75, linewidth=1.5, label=r["axis"])
    ax.set_ylabel("best validation accuracy")
    ax.set_title(f"p=28 — {family.upper()}: biological variations vs matched artificial controls")
    ax.set_ylim(0, 1.0)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=False))
    ax.legend(by_label.values(), by_label.keys(), fontsize=8, loc="lower right")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _baseline_pair_ids(family: str) -> tuple[str, str]:
    if family == "gru":
        return (
            "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
            "art_gru_H512_p28_B11951",
        )
    return (
        "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
        "art_rnn_H512_p28_B10927",
    )


def _temporal_row(run_id: str, run_dir: Path, family: str) -> dict:
    paradigm = "biological" if run_id.startswith(("gru_bio", "rnn_bio_full")) else "artificial"
    raw = tc.load_json(run_dir / "config.json") if (run_dir / "config.json").is_file() else {}
    row: dict = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "family": family,
        "paradigm": paradigm,
        "lr_variant": tc.axis_from_run_id(run_id),
        "lr": float(raw.get("lr", 0)),
    }
    if paradigm == "artificial":
        _load_lookups()
        m = (_MANIFEST_BY_ID or {}).get(run_id, {})
        row["hidden_size"] = int(m.get("hidden_size", raw.get("hidden_size", 0)))
    return row


def _plot_training_val_curves(
    runs: list[tuple[str, Path, str]],
    out_path: Path,
    *,
    title: str,
) -> None:
    from nn_model_artificial.viz import load_metrics_df as load_art_metrics
    from nn_model_biological.common.viz import load_metrics_df as load_bio_metrics

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for run_id, run_dir, label in runs:
        if not (run_dir / "metrics.csv").is_file():
            continue
        loader = load_bio_metrics if run_id.startswith(("gru_bio", "rnn_bio")) else load_art_metrics
        df = loader(run_dir)
        ax.plot(df["epoch"], df["val_acc"], "o-", markersize=3, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy")
    ax.set_title(title)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_prefix_online(
    curves: list,
    out_path: Path,
    *,
    title: str,
) -> None:
    """Prefix accuracy vs timestep (online prediction), cf. temporal_bio_vs_art_comparison."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for cr in curves:
        style = "o-" if cr.paradigm == "biological" else "s--"
        ax.plot(cr.timesteps, cr.prefix_acc, style, label=cr.label, linewidth=1.8, markersize=4)
    ax.set_xlabel("timestep")
    ax.set_ylabel("prefix accuracy (val)")
    ax.set_title(title)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _eval_prefix_curve(
    row: dict,
    cache_path: Path,
    *,
    max_batches: int,
    device: str,
):
    from dataclasses import replace

    import nn_model_artificial.eval as art_eval
    import temporal_compare_helpers as tch

    if row["paradigm"] == "artificial":
        orig_load = art_eval.load_run_config

        def _patched_load(run_dir: Path):
            cfg, meta = orig_load(run_dir)
            return replace(cfg, cache_path=cache_path), meta

        art_eval.load_run_config = _patched_load
        try:
            return tch.eval_temporal_curve(
                row,
                cache_path=cache_path,
                split="val",
                max_batches=max_batches,
                device=device,
            )
        finally:
            art_eval.load_run_config = orig_load
    return tch.eval_temporal_curve(
        row,
        cache_path=cache_path,
        split="val",
        max_batches=max_batches,
        device=device,
    )


def _prefix_curves_for_family(
    ctx: tc.StudyContext,
    family: str,
    *,
    max_batches: int = 32,
) -> list:
    import torch

    cache_path = _portable_artifacts(artifacts_dir_fallback()) / "pmnist_cache_p28.pt"
    if not cache_path.is_file():
        raise FileNotFoundError(f"missing cache {cache_path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    curves = []
    bio_id, art_id = _baseline_pair_ids(family)
    pool_id = None
    for rid in ctx.bio_dirs:
        if tc.axis_from_run_id(rid) == "pool_mean_tail" and tc.pixels_from_run_id(rid) == 28:
            pool_id = rid
            break
    for rid in (bio_id, pool_id, art_id):
        if rid is None:
            continue
        d = ctx.bio_dirs.get(rid) or ctx.art_dirs.get(rid)
        if d is None:
            continue
        row = _temporal_row(rid, d, family)
        if rid == bio_id:
            row["label"] = f"bio {family} (baseline, last step)"
        elif rid == pool_id:
            row["label"] = f"bio {family} (mean tail K=5)"
        else:
            row["label"] = f"art {family} (last step)"
        cr = _eval_prefix_curve(row, cache_path, max_batches=max_batches, device=device)
        cr.label = row["label"]
        curves.append(cr)
    return curves


def _write_status_tex(complete: int, total: int, warnings: list[str]) -> None:
    warn_txt = " ".join(warnings) if warnings else ""
    text = (
        f"Partial deliverable --- {complete}/{total} training runs complete. "
        f"Additional regimes planned. {warn_txt}"
    )
    text = text.replace("_", r"\_").replace("%", r"\%")
    body = (
        "% auto-generated\n"
        f"\\noindent\\colorbox{{orange!15}}{{\\parbox{{\\dimexpr\\linewidth-2\\fboxsep}}{{\\small {text}}}}}\n"
    )
    (GEN_DIR / "status_banner.tex").write_text(body, encoding="utf-8")


def main() -> int:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _load_lookups()

    paths = tc.init_paths(ROOT)
    complete = _count_complete()
    total = len(FINAL_RUN_IDS)
    warnings: list[str] = []

    _df_to_tex(_regime_table(), GEN_DIR / "regime_p.tex")
    _df_to_tex(_variations_trainable_table(paths), GEN_DIR / "variations_trainable.tex")
    _df_to_tex(_match_groups_table(), GEN_DIR / "match_groups.tex")

    for family in ("gru", "rnn"):
        ctx = tc.build_study(family, paths)
        bio_p28 = {
            k: v
            for k, v in ctx.bio_dirs.items()
            if k in FINAL_RUN_IDS and tc.pixels_from_run_id(k) == 28
        }
        art_p28 = {
            k: v
            for k, v in ctx.art_dirs.items()
            if k in FINAL_RUN_IDS and tc.pixels_from_run_id(k) == 28
        }

        if len(bio_p28) != 7:
            warnings.append(f"{family}: expected 7 bio p28, got {len(bio_p28)}.")
        if len(art_p28) != 2:
            warnings.append(f"{family}: expected 2 art p28, got {len(art_p28)}.")

        fair28 = _fair_df_external(ctx, p=28)
        _fair_table_with_highlight(fair28, GEN_DIR / f"{family}_fair_p28_highlight.tex")

        fair14_raw = tc.fair_pairing_rows(ctx, p=14)
        _df_to_tex(_rename_fair_p14(fair14_raw, ctx), GEN_DIR / f"{family}_fair_p14.tex")
        dpp = tc.delta_pp_table(ctx)
        _df_to_tex(_rename_delta_pp(dpp), GEN_DIR / f"{family}_delta_pp.tex")

        _plot_p28_axes(ctx, family, FIG_DIR / f"{family}_p28_axes.pdf")

        bio_id, art_id = _baseline_pair_ids(family)
        train_runs: list[tuple[str, Path, str]] = []
        if bio_id in ctx.bio_dirs:
            train_runs.append((bio_id, ctx.bio_dirs[bio_id], "biological baseline"))
        if art_id in ctx.art_dirs:
            train_runs.append((art_id, ctx.art_dirs[art_id], "artificial control"))
        _plot_training_val_curves(
            train_runs,
            FIG_DIR / f"{family}_learning_curves.pdf",
            title=f"{family.upper()} p=28 — validation accuracy vs epoch",
        )
        try:
            prefix_curves = _prefix_curves_for_family(ctx, family, max_batches=32)
            _plot_prefix_online(
                prefix_curves,
                FIG_DIR / f"{family}_prefix_online.pdf",
                title=f"{family.upper()} p=28 — prefix accuracy through time (val)",
            )
        except Exception as exc:
            warnings.append(f"{family}: prefix-online plot skipped ({exc}).")

    _write_status_tex(complete, total, warnings)

    print(f"Complete runs: {complete}/{total}")
    if warnings:
        for w in warnings:
            print(f"  warning: {w}")
    print(f"Wrote tables -> {GEN_DIR}")
    print(f"Wrote figures -> {FIG_DIR}")
    print("\nBuild PDF:")
    print("  cd PartI/nn_model/docs && pdflatex h512_progress_report.tex")
    return 0 if complete == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
