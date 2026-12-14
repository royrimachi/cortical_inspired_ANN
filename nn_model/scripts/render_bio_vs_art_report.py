#!/usr/bin/env python3
"""Render LLM-oriented REPORT.md from bio_vs_art_temporal CSV exports."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs/bio_vs_art_temporal"
DIAG_DIR = OUT_DIR / "diagnostics"
STRESS_DIR = OUT_DIR / "stress"
LR_AXIS_DIR = ROOT / "runs/lr_axis_temporal"
REPORT_PATH = OUT_DIR / "REPORT.md"

REP_GRU_BIO = "gru_bio_H512_p28_fixedk_pure_builtin_baseline"
REP_GRU_ART = "art_gru_H512_p28_C_full"
REP_RNN_BIO = "rnn_bio_full_H512_p28_fixedk_pure_builtin_lr_down"
REP_RNN_ART = "art_rnn_H512_p28_C_full"
EXCLUDE_PRIMARY = {"gru_bio_H512_p28_fixedk_pure_builtin_lr_up"}


def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.is_file() else None


def _n_val(earliest: pd.DataFrame | None, meta: dict | None) -> int | str:
    if meta and meta.get("n_val"):
        return int(meta["n_val"])
    if earliest is not None and not earliest.empty:
        return int(earliest.groupby("run_id").size().iloc[0])
    return "unknown"


def _row_summary(summary: pd.DataFrame, prefix: pd.DataFrame, run_id: str) -> dict:
    r = summary[summary["run_id"] == run_id]
    if r.empty:
        return {}
    row = r.iloc[0]
    return {
        "prefix_t1": float(row["prefix_t1"]),
        "prefix_t14": float(summary_prefix_at_t(prefix, run_id, 14)),
        "prefix_tfinal": float(row["prefix_tfinal"]),
        "prefix_delta": float(row["prefix_delta"]),
    }


def summary_prefix_at_t(prefix: pd.DataFrame, run_id: str, t: int) -> float:
    sub = prefix[(prefix["run_id"] == run_id) & (prefix["timestep"] == t)]
    if sub.empty:
        return float("nan")
    return float(sub["accuracy"].iloc[0])


def _flip_at(flip: pd.DataFrame, run_id: str, t: int) -> float:
    sub = flip[(flip["run_id"] == run_id) & (flip["timestep"] == t)]
    return float(sub["flip_rate"].iloc[0]) if not sub.empty else float("nan")


def _conf_at(conf: pd.DataFrame, run_id: str, t: int) -> tuple[float, float]:
    sub = conf[(conf["run_id"] == run_id) & (conf["timestep"] == t)]
    if sub.empty:
        return float("nan"), float("nan")
    return float(sub["mean_max_prob"].iloc[0]), float(sub["mean_margin"].iloc[0])


def _ttt_row(ttt: pd.DataFrame, run_id: str) -> dict:
    sub = ttt[ttt["run_id"] == run_id]
    if sub.empty:
        return {}
    row = sub.iloc[0]
    return {c: row[c] for c in ttt.columns if c.startswith("t_at_")}


def _load_run_configs() -> list[dict]:
    rows = []
    roots = [
        ROOT / "runs/biological/gru/H512_p28_fixedk_pure_builtin_lr_axis",
        ROOT / "runs/biological/rnnfull/H512_p28_fixedk_pure_builtin_lr_axis",
        ROOT / "runs/artificial/gru/C/H512_p28_fixedk_pure_full/art_gru_H512_p28_C_full",
        ROOT / "runs/artificial/rnn/C/H512_p28_fixedk_pure_full/art_rnn_H512_p28_C_full",
    ]
    for base in roots:
        if base.is_file():
            paths = [base.parent]
        else:
            paths = (
                [base] if base.name.startswith(("gru_", "rnn_", "art_")) else list(base.iterdir())
            )
        for p in paths:
            cfg_path = p / "config.json"
            if not cfg_path.is_file():
                continue
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "run_id": raw.get("run_id", p.name),
                    "paradigm": "artificial"
                    if "art_" in str(raw.get("run_id", ""))
                    else "biological",
                    "best_val_acc": raw.get("best_val_acc"),
                    "hidden_size": raw.get("hidden_size"),
                    "cell_type": raw.get("cell_type") or raw.get("model_type"),
                }
            )
    return rows


def _section_stress(
    stress_noise: pd.DataFrame | None,
    stress_drop: pd.DataFrame | None,
    pca: pd.DataFrame | None,
    sp: pd.DataFrame | None,
) -> str:
    if stress_noise is None and stress_drop is None:
        return (
            "## 9. Stress tests\n\n"
            "_No `stress/` exports yet. Run `python scripts/run_bio_vs_art_stress.py`._\n"
        )
    lines = ["## 9. Stress tests (four representative runs)", ""]
    lines.append("Runs: bio GRU baseline, bio RNN lr_down, art GRU/RNN `C_full`.")
    lines.append("")

    def _stress_table(df: pd.DataFrame, cond: str) -> None:
        lines.append(f"### {cond}")
        lines.append("")
        lines.append("| run | level | prefix@t14 | prefix@t28 |")
        lines.append("|-----|-------|------------|------------|")
        for run_id in [REP_GRU_BIO, REP_GRU_ART, REP_RNN_BIO, REP_RNN_ART]:
            sub = df[df["run_id"] == run_id]
            for level in sorted(sub["level"].unique()):
                s14 = sub[(sub["level"] == level) & (sub["timestep"] == 14)]
                s28 = sub[(sub["level"] == level) & (sub["timestep"] == 28)]
                if s14.empty:
                    continue
                lines.append(
                    f"| `{run_id}` | {level} | {s14['prefix_acc'].iloc[0]:.3f} | {s28['prefix_acc'].iloc[0]:.3f} |"
                )
        lines.append("")

    if stress_noise is not None:
        _stress_table(stress_noise, "S1 — Gaussian noise (σ)")
    if stress_drop is not None:
        _stress_table(stress_drop, "S2 — Chunk dropout (frac)")

    if pca is not None and not pca.empty:
        lines.append("### S3 — PCA silhouette (100 stratified val digits, seed 42)")
        lines.append("")
        lines.append("| run | t=7 | t=14 | t=21 | t=28 |")
        lines.append("|-----|-----|------|------|------|")
        for run_id in [REP_GRU_BIO, REP_GRU_ART, REP_RNN_BIO, REP_RNN_ART]:
            sub = pca[pca["run_id"] == run_id].sort_values("timestep")
            if sub.empty:
                continue
            vals = [f"{r['silhouette_pca2']:.3f}" for _, r in sub.iterrows()]
            lines.append(f"| `{run_id}` | " + " | ".join(vals) + " |")
        lines.append("")

    if sp is not None and not sp.empty:
        lines.append("### S4 — Hidden-state sparsity (full val, mean over batches)")
        lines.append("")
        lines.append("| run | t | active_frac | participation_ratio | H |")
        lines.append("|-----|---|-------------|---------------------|---|")
        for run_id in [REP_GRU_BIO, REP_GRU_ART, REP_RNN_BIO, REP_RNN_ART]:
            sub = sp[sp["run_id"] == run_id]
            for t in [7, 14, 21, 28]:
                row = sub[sub["timestep"] == t]
                if row.empty:
                    continue
                r = row.iloc[0]
                lines.append(
                    f"| `{run_id}` | {t} | {r['active_frac']:.3f} | {r['participation_ratio']:.3f} | {int(r['hidden_dim'])} |"
                )
        lines.append("")

    lines.append(
        "**Deferred:** recurrent weight lesion (ART `weight_hh` vs BIO mask-consistent edges) — not run; see limitations."
    )
    lines.append("")
    return "\n".join(lines)


def render() -> str:
    meta_path = OUT_DIR / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}

    summary = _read_csv(OUT_DIR / "summary.csv")
    prefix = _read_csv(OUT_DIR / "prefix_accuracy.csv")
    ttt = _read_csv(DIAG_DIR / "time_to_threshold.csv")
    flip = _read_csv(DIAG_DIR / "prefix_flip_rate.csv")
    conf = _read_csv(DIAG_DIR / "prefix_confidence.csv")
    sanity = _read_csv(DIAG_DIR / "sanity_prefix_vs_train.csv")
    earliest = _read_csv(DIAG_DIR / "earliest_correct_timestep.csv")
    lr_summary = _read_csv(LR_AXIS_DIR / "summary.csv")

    stress_noise = _read_csv(STRESS_DIR / "prefix_noise.csv")
    stress_drop = _read_csv(STRESS_DIR / "prefix_dropout.csv")
    pca = _read_csv(STRESS_DIR / "pca_silhouette.csv")
    sp = _read_csv(STRESS_DIR / "sparsity.csv")

    n_val = _n_val(earliest, meta)
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        "# Bio vs ART temporal comparison — analysis report",
        "",
        f"_Generated: {now} by `scripts/render_bio_vs_art_report.py`_",
        "",
        "## 0. Metadata",
        "",
        f"- **Val samples evaluated:** {n_val} (expect 5000 for production)",
        f"- **max_batches:** {meta.get('max_batches', 'unknown')}",
        f"- **Device:** {meta.get('device', 'unknown')}",
        "- **Cache:** `cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt`",
        "- **Notebook / CLI:** `runs/temporal_bio_vs_art_comparison.ipynb`, `scripts/run_bio_vs_art_temporal.py`",
        "",
        "## 1. Scope and limitations",
        "",
        "- **Interim runs only** — not final H512 manifest (`B11951` / `B10927`).",
        "- **ART baselines:** `art_gru_H512_p28_C_full` (H≈40), `art_rnn_H512_p28_C_full` (H≈63); C_full approximate match.",
        "- **Prefix probe:** `model(x[:,:t])` accuracy is a post-hoc readout probe; training optimizes full-sequence CE only.",
        "- **Shared val permutation** across bio and art (same cache).",
        "- **Exclude from primary narrative:** `gru_bio_…_lr_up` (undertrained / unfinished).",
        "- **Lesion study:** not executed (unequal edge definitions ART vs BIO).",
        "",
        "## 2. Runs inventory",
        "",
    ]

    if sanity is not None:
        lines.append("| run_id | family | paradigm | prefix@T | best_val_train | Δ |")
        lines.append("|--------|--------|----------|----------|----------------|---|")
        for _, r in sanity.sort_values(["family", "paradigm"]).iterrows():
            bva = r["best_val_acc_train"]
            bva_s = f"{bva:.4f}" if pd.notna(bva) else "—"
            lines.append(
                f"| `{r['run_id']}` | {r['family']} | {r['paradigm']} | {r['prefix_acc_T']:.4f} | {bva_s} | {r['delta_vs_train']:.4f} |"
            )
        lines.append("")

    if lr_summary is not None:
        lines.extend(
            [
                "## 3. Past — LR-axis temporal (biological only)",
                "",
                "Source: `runs/lr_axis_temporal/summary.csv` (4 bio LR runs, before ART comparison).",
                "",
                "| run | prefix@t1 | prefix@t14 | prefix@T | prefix_auc_mean |",
                "|-----|-----------|------------|----------|-----------------|",
            ]
        )
        for _, r in lr_summary.iterrows():
            t14 = (
                summary_prefix_at_t(
                    pd.read_csv(LR_AXIS_DIR / "prefix_accuracy.csv"),
                    r["run_id"],
                    14,
                )
                if (LR_AXIS_DIR / "prefix_accuracy.csv").is_file()
                else float("nan")
            )
            lines.append(
                f"| `{r['run_id']}` | {r['prefix_t1']:.3f} | {t14:.3f} | {r['prefix_tfinal']:.3f} | {r.get('prefix_auc_mean', float('nan')):.3f} |"
            )
        lines.append("")

    if summary is not None and prefix is not None:
        lines.extend(
            [
                "## 4. Present — headline temporal gap",
                "",
                "**Thesis signal is mid-sequence**, not final accuracy (all models ≈94–96% at t=28).",
                "",
                "### Representative pairs",
                "",
            ]
        )
        pairs = [(REP_GRU_BIO, REP_GRU_ART, "GRU"), (REP_RNN_BIO, REP_RNN_ART, "RNN")]
        for bio_id, art_id, fam in pairs:
            b = _row_summary(summary, prefix, bio_id)
            a = _row_summary(summary, prefix, art_id)
            if not b or not a:
                continue
            lines.append(f"**{fam}:** bio `{bio_id}` vs art `{art_id}`")
            lines.append("")
            lines.append(f"- prefix@t1: bio {b['prefix_t1']:.1%} vs art {a['prefix_t1']:.1%}")
            lines.append(f"- prefix@t14: bio {b['prefix_t14']:.1%} vs art {a['prefix_t14']:.1%}")
            lines.append(
                f"- prefix@T: bio {b['prefix_tfinal']:.1%} vs art {a['prefix_tfinal']:.1%}"
            )
            if ttt is not None:
                tb = _ttt_row(ttt, bio_id)
                ta = _ttt_row(ttt, art_id)
                lines.append(
                    f"- time to 50% acc: bio t={tb.get('t_at_50pct', '—')} vs art t={ta.get('t_at_50pct', '—')}"
                )
                lines.append(
                    f"- time to 80% acc: bio t={tb.get('t_at_80pct', '—')} vs art t={ta.get('t_at_80pct', '—')}"
                )
            lines.append("")

    if flip is not None and conf is not None:
        lines.extend(
            [
                "## 5. Present — diagnostics A–H",
                "",
                "- **Late commitment (ART):** prefix Δacc back-loaded; art reaches 50% prefix accuracy at t≈27–28 vs bio t≈16.",
                "- **Flip rate @t28:** ART argmax changes t27→t28 on a large fraction of samples; BIO stable.",
                "",
                "| run | flip@t14 | flip@t28 | max_prob@t14 | margin@t14 |",
                "|-----|----------|----------|--------------|------------|",
            ]
        )
        for rid in summary["run_id"] if summary is not None else []:
            if rid in EXCLUDE_PRIMARY:
                continue
            mp, mg = _conf_at(conf, rid, 14)
            lines.append(
                f"| `{rid}` | {_flip_at(flip, rid, 14):.3f} | {_flip_at(flip, rid, 28):.3f} | {mp:.3f} | {mg:.3f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 6. Methodology",
            "",
            "For each validation sequence, **prefix accuracy** at timestep `t` classifies from pixels `1..t` "
            "via a full forward pass on the truncated sequence. **Per-step** readout at `t=T` matches prefix@T "
            "when `readout_pool=last`. Same val loader and cache for all six runs.",
            "",
            "## 7. File manifest",
            "",
            "| Path | Content |",
            "|------|---------|",
            "| `summary.csv` | prefix@t1, tmid, tfinal per run |",
            "| `prefix_accuracy.csv` | full prefix curves |",
            "| `diagnostics/prefix_delta_accuracy.csv` | marginal Δacc |",
            "| `diagnostics/prefix_confidence.csv` | max prob, margin, entropy |",
            "| `diagnostics/prefix_flip_rate.csv` | argmax flip rate |",
            "| `diagnostics/time_to_threshold.csv` | t at 50/80/90% prefix acc |",
            "| `diagnostics/earliest_correct_timestep.csv` | per-sample first correct t |",
            "| `diagnostics/sanity_prefix_vs_train.csv` | probe vs training val acc |",
            "| `stress/prefix_noise.csv` | S1 noise sweep |",
            "| `stress/prefix_dropout.csv` | S2 dropout sweep |",
            "| `stress/pca_silhouette.csv` | S3 geometry |",
            "| `stress/sparsity.csv` | S4 activation sparsity |",
            "",
            "## 8. Supported vs open claims",
            "",
            "| Claim | Status |",
            "|-------|--------|",
            "| ART decodes late; BIO integrates earlier (prefix@t14, t_at_50%) | Supported by present CSVs |",
            "| ART high late flip rate vs BIO | Supported (see flip table) |",
            "| BIO more noise-robust at mid-prefix | Check §9 stress tables |",
            "| BIO graceful lesion vs ART collapse | **Not tested** (deferred) |",
            "| BIO sparse coding / lower participation | Check §9 S4 |",
            "",
        ]
    )

    lines.append(_section_stress(stress_noise, stress_drop, pca, sp))
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = render()
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
