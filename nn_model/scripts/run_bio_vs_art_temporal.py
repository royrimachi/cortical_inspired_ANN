#!/usr/bin/env python3
"""Export temporal bio vs art metrics (notebook-equivalent, no Jupyter)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import temporal_compare_helpers as tch  # noqa: E402

CACHE_PATH = ROOT.parent / "cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt"
OUT_DIR = ROOT / "runs/bio_vs_art_temporal"
DIAG_DIR = OUT_DIR / "diagnostics"
BIO_GRU_ROOT = ROOT / "runs/biological/gru/H512_p28_fixedk_pure_builtin_lr_axis"
BIO_RNN_ROOT = ROOT / "runs/biological/rnnfull/H512_p28_fixedk_pure_builtin_lr_axis"
ART_RUNS = [
    {
        "run_id": "art_gru_H512_p28_C_full",
        "run_dir": ROOT / "runs/artificial/gru/C/H512_p28_fixedk_pure_full/art_gru_H512_p28_C_full",
        "family": "gru",
        "paradigm": "artificial",
    },
    {
        "run_id": "art_rnn_H512_p28_C_full",
        "run_dir": ROOT / "runs/artificial/rnn/C/H512_p28_fixedk_pure_full/art_rnn_H512_p28_C_full",
        "family": "rnn",
        "paradigm": "artificial",
    },
]

STYLE = {"biological": "-", "artificial": "--"}
COLOR = {"biological": "C0", "artificial": "C1"}


def _export_curves(curves: list[tch.CurveResult], runs: list[dict]) -> None:
    prefix_rows, step_rows, summary_rows = [], [], []
    for cr in curves:
        base = {k: getattr(cr, k) for k in ("run_id", "label", "family", "paradigm", "split")}
        for t, a in zip(cr.timesteps, cr.prefix_acc, strict=False):
            prefix_rows.append({**base, "metric": "prefix", "timestep": t, "accuracy": a})
        for t, a in zip(cr.timesteps, cr.step_acc, strict=False):
            step_rows.append({**base, "metric": "step", "timestep": t, "accuracy": a})
        mid = len(cr.timesteps) // 2
        summary_rows.append(
            {
                **base,
                "prefix_t1": cr.prefix_acc[0],
                "prefix_tmid": cr.prefix_acc[mid - 1],
                "prefix_tfinal": cr.prefix_acc[-1],
                "prefix_delta": cr.prefix_acc[-1] - cr.prefix_acc[0],
                "step_tfinal": cr.step_acc[-1],
                "prefix_minus_step_final": cr.prefix_acc[-1] - cr.step_acc[-1],
            }
        )
    pd.DataFrame(prefix_rows).to_csv(OUT_DIR / "prefix_accuracy.csv", index=False)
    pd.DataFrame(step_rows).to_csv(OUT_DIR / "step_accuracy.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "summary.csv", index=False)


def _export_diagnostics(diag_results: list[tch.PrefixDiagnostics], runs: list[dict]) -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    delta_rows, conf_rows, flip_rows, ttt_rows, earliest_rows = [], [], [], [], []
    for d in diag_results:
        base = {
            "run_id": d.run_id,
            "label": d.label,
            "family": d.family,
            "paradigm": d.paradigm,
            "split": d.split,
        }
        frames = tch.diagnostics_to_frames(d)
        delta_rows.extend(frames["accuracy"])
        conf_rows.extend(frames["confidence"])
        flip_rows.extend(frames["flip"])
        ttt_rows.append({**base, **tch.time_to_threshold(d)})
        if d.per_sample_preds.size:
            ec = tch.earliest_correct_timestep(d.per_sample_preds, d.per_sample_labels)
            for i, t_first in enumerate(ec):
                earliest_rows.append(
                    {**base, "sample_index": int(i), "earliest_correct_t": int(t_first)}
                )

    pd.DataFrame(delta_rows).to_csv(DIAG_DIR / "prefix_delta_accuracy.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(DIAG_DIR / "prefix_confidence.csv", index=False)
    pd.DataFrame(flip_rows).to_csv(DIAG_DIR / "prefix_flip_rate.csv", index=False)
    pd.DataFrame(ttt_rows).to_csv(DIAG_DIR / "time_to_threshold.csv", index=False)
    pd.DataFrame(earliest_rows).to_csv(DIAG_DIR / "earliest_correct_timestep.csv", index=False)

    torch.manual_seed(42)
    ref = next((d for d in diag_results if d.per_sample_preds.size), None)
    traj_rows: list[dict] = []
    if ref is not None:
        example_idx = tch.select_trajectory_example_indices(
            ref.per_sample_labels, n_examples=12, seed=42
        )
        for d in diag_results:
            if d.per_sample_preds.size == 0:
                continue
            for local_i, gi in enumerate(example_idx):
                label = int(d.per_sample_labels[gi])
                for ti, t in enumerate(d.timesteps):
                    traj_rows.append(
                        {
                            "run_id": d.run_id,
                            "label": d.label,
                            "family": d.family,
                            "paradigm": d.paradigm,
                            "example_slot": int(local_i),
                            "val_index": int(gi),
                            "true_digit": label,
                            "timestep": t,
                            "pred_digit": int(d.per_sample_preds[gi, ti]),
                        }
                    )
        pd.DataFrame(traj_rows).to_csv(DIAG_DIR / "example_trajectories.csv", index=False)

    sanity_rows = []
    for d in diag_results:
        row = next((r for r in runs if r["run_id"] == d.run_id), {})
        bva = row.get("best_val_acc")
        sanity_rows.append(
            {
                "run_id": d.run_id,
                "label": d.label,
                "family": d.family,
                "paradigm": d.paradigm,
                "prefix_acc_T": d.prefix_acc[-1],
                "best_val_acc_train": bva,
                "delta_vs_train": (d.prefix_acc[-1] - float(bva)) if bva is not None else np.nan,
            }
        )
    pd.DataFrame(sanity_rows).to_csv(DIAG_DIR / "sanity_prefix_vs_train.csv", index=False)


def _plot_diagnostics_csv() -> None:
    delta_df = pd.read_csv(DIAG_DIR / "prefix_delta_accuracy.csv")
    conf_df = pd.read_csv(DIAG_DIR / "prefix_confidence.csv")
    flip_df = pd.read_csv(DIAG_DIR / "prefix_flip_rate.csv")
    ttt_df = pd.read_csv(DIAG_DIR / "time_to_threshold.csv")

    def plot_family(df, ycol, fname, ylabel):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, family in zip(axes, ("gru", "rnn"), strict=False):
            sub = df[df["family"] == family]
            for (paradigm, label), g in sub.groupby(["paradigm", "label"]):
                ax.plot(
                    g["timestep"],
                    g[ycol],
                    label=label,
                    linestyle=STYLE.get(paradigm, "-"),
                    color=COLOR.get(paradigm),
                    alpha=0.9 if paradigm == "biological" else 0.75,
                )
            ax.set_title(f"{family.upper()} — {ycol}")
            ax.set_xlabel("timestep t")
            ax.set_ylabel(ylabel)
            ax.set_xlim(1, 28)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(DIAG_DIR / fname, dpi=150)
        plt.close(fig)

    plot_family(delta_df, "prefix_delta_acc", "marginal_gain.png", "Δ accuracy")
    plot_family(conf_df, "mean_max_prob", "confidence_margin.png", "P(argmax)")
    plot_family(flip_df.dropna(subset=["flip_rate"]), "flip_rate", "flip_rate.png", "flip rate")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    thr_cols = [c for c in ttt_df.columns if c.startswith("t_at_")]
    for ax, family in zip(axes, ("gru", "rnn"), strict=False):
        sub = ttt_df[ttt_df["family"] == family].reset_index(drop=True)
        w = 0.25
        for j, col in enumerate(thr_cols):
            vals = sub[col].fillna(29).astype(float)
            ax.bar(np.arange(len(sub)) + j * w, vals, width=w, label=col.replace("t_at_", "") + "%")
        ax.set_xticks(np.arange(len(sub)) + w)
        ax.set_xticklabels(sub["label"], rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("first t")
        ax.set_title(f"{family.upper()} — time to threshold")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "time_to_threshold.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-batches", type=int, default=None, help="None = full val (5000)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-plots", action="store_true")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "max_batches": args.max_batches,
        "device": device,
        "n_runs": 0,
    }

    bio = tch.discover_bio_lr_runs(BIO_GRU_ROOT, BIO_RNN_ROOT)
    art = tch.build_art_run_rows(ART_RUNS)
    runs = bio + art
    meta["n_runs"] = len(runs)

    curves: list[tch.CurveResult] = []
    diag_results: list[tch.PrefixDiagnostics] = []
    for row in runs:
        print("curve", row["run_id"])
        curves.append(
            tch.eval_temporal_curve(
                row,
                cache_path=CACHE_PATH,
                max_batches=args.max_batches,
                device=device,
            )
        )
        print("diag", row["run_id"])
        diag_results.append(
            tch.eval_prefix_diagnostics(
                row,
                cache_path=CACHE_PATH,
                max_batches=args.max_batches,
                device=device,
            )
        )

    _export_curves(curves, runs)
    _export_diagnostics(diag_results, runs)
    if not args.skip_plots:
        _plot_diagnostics_csv()

    n_val = len(diag_results[0].per_sample_labels) if diag_results else 0
    meta["n_val"] = n_val
    (OUT_DIR / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done. n_val={n_val} -> {OUT_DIR}")


if __name__ == "__main__":
    main()
