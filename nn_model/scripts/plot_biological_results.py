#!/usr/bin/env python3
"""Generate thesis figures from all thesis-suite biological (BIO) runs."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from thesis_suite_figures import (  # noqa: E402
    MEMORIA_FIGURES,
    SuiteRun,
    canonical_bio_final_runs,
    load_metrics_df,
    load_suite_runs,
    short_run_label,
)

COLORS = {
    "gru": "#2E7D32",
    "rnnfull": "#1565C0",
    "rnn": "#6A1B9A",
}


def _family_key(run: SuiteRun) -> str:
    if run.run_id.startswith("gru_bio"):
        return "gru"
    if "rnn_bio_full" in run.run_id:
        return "rnnfull"
    return "rnn"


def _plot_run_curve(ax, run: SuiteRun, *, label: str | None = None) -> None:
    df = load_metrics_df(run)
    fk = _family_key(run)
    ax.plot(
        df["epoch"],
        df["val_acc"],
        color=COLORS.get(fk, "#555555"),
        linewidth=1.4,
        label=label or short_run_label(run.run_id),
        alpha=0.9,
    )
    if run.best_epoch is not None and run.best_val is not None:
        ax.plot(
            run.best_epoch,
            run.best_val,
            marker="*",
            markersize=10,
            color=COLORS.get(fk, "#555555"),
            markeredgecolor="black",
            markeredgewidth=0.4,
            zorder=5,
        )


def plot_canonical_learning_curves(out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=True)
    panels = [
        (14, "gru", axes[0, 0]),
        (14, "rnnfull", axes[0, 1]),
        (28, "gru", axes[1, 0]),
        (28, "rnnfull", axes[1, 1]),
    ]
    for p, fk, ax in panels:
        title = "Bio GRU" if fk == "gru" else "Bio RNN"
        ax.set_title(f"$p={p}$, {title}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation accuracy")
        ax.set_ylim(0.08, 1.0)
        ax.grid(True, alpha=0.3)
        for run in canonical_bio_final_runs():
            if run.p != p or _family_key(run) != fk:
                continue
            _plot_run_curve(ax, run)
            ax.legend(fontsize=9, loc="lower right")

    fig.suptitle(
        "Biological baseline training curves (canonical fair pairs)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_all_by_group(out_path: Path) -> None:
    runs = load_suite_runs(phase="BIO")
    groups = ["final", "fashion", "trainaug", "random_conn", "elman_pc"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=True)
    axes_flat = list(axes.flat)
    for ax, grp in zip(axes_flat, groups, strict=False):
        ax.set_title(grp.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation accuracy")
        ax.set_ylim(0.08, 1.0)
        ax.grid(True, alpha=0.3)
        for run in runs:
            if run.group != grp:
                continue
            _plot_run_curve(ax, run)
        ax.legend(fontsize=6, loc="lower right")
    axes_flat[-1].axis("off")
    fig.suptitle("All biological runs (thesis suite)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_summary_bar(out_path: Path) -> None:
    runs = sorted(load_suite_runs(phase="BIO"), key=lambda r: (r.group, r.p, r.run_id))
    labels = [short_run_label(r.run_id) for r in runs]
    vals = [(r.best_val or 0.0) * 100 for r in runs]
    colors = [COLORS.get(_family_key(r), "#777777") for r in runs]

    fig_h = max(6, 0.32 * len(runs))
    fig, ax = plt.subplots(figsize=(10, fig_h))
    y = np.arange(len(runs))
    ax.barh(y, vals, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Best validation accuracy (%)")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)
    for i, (val, ep) in enumerate(zip(vals, [r.best_epoch for r in runs], strict=False)):
        ax.text(val + 0.4, i, f"{val:.1f}% @ ep{ep}", va="center", fontsize=6)
    ax.set_title("Biological models: all thesis-suite runs", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def main() -> None:
    MEMORIA_FIGURES.mkdir(parents=True, exist_ok=True)
    n = len(load_suite_runs(phase="BIO"))
    print(f"Thesis-suite BIO runs: {n}")
    plot_canonical_learning_curves(MEMORIA_FIGURES / "biological_learning_curves.png")
    plot_all_by_group(MEMORIA_FIGURES / "biological_learning_curves_all.png")
    plot_summary_bar(MEMORIA_FIGURES / "biological_summary_bar.png")
    print("Done.")


if __name__ == "__main__":
    main()
