#!/usr/bin/env python3
"""Generate thesis figures from all thesis-suite standard-baseline (ART) runs.

Reads metrics.csv via thesis_manifest.json + runs/artificial/ and produces:
  - artificial_learning_curves.png       (single overlay, 4 canonical fair pairs)
  - artificial_learning_curves_all.png     (all 14 ART runs by group)
  - artificial_summary_bar.png           (best val for all ART runs)
"""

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
    canonical_art_final_runs,
    load_metrics_df,
    load_suite_runs,
    short_run_label,
)

COLORS = {"gru": "#2196F3", "rnn": "#FF9800"}
MARKERS = {"gru": "o", "rnn": "s"}


def _model_key(run: SuiteRun) -> str:
    return "gru" if "gru" in run.run_id else "rnn"


def _plot_run_curve(ax, run: SuiteRun, *, label: str | None = None) -> None:
    df = load_metrics_df(run)
    mk = _model_key(run)
    lbl = label or short_run_label(run.run_id)
    ax.plot(
        df["epoch"],
        df["val_acc"],
        color=COLORS[mk],
        marker=MARKERS[mk],
        markersize=3,
        linewidth=1.5,
        label=lbl,
        alpha=0.85,
    )
    if run.best_epoch is not None and run.best_val is not None:
        ax.axvline(run.best_epoch, color=COLORS[mk], linestyle="--", alpha=0.4, linewidth=1)
        ax.plot(
            run.best_epoch,
            run.best_val,
            marker="*",
            markersize=12,
            color=COLORS[mk],
            markeredgecolor="black",
            markeredgewidth=0.5,
            zorder=5,
        )


def plot_canonical_learning_curves(out_path: Path) -> None:
    """Single overlay plot with the 4 canonical fair-pair standard baselines."""
    fig, ax = plt.subplots(figsize=(10, 6))
    runs = sorted(canonical_art_final_runs(), key=lambda r: (r.p, _model_key(r), r.run_id))

    style_by_key = {
        (14, "gru"): {"color": "#42A5F5", "marker": "o"},
        (14, "rnn"): {"color": "#FFB74D", "marker": "s"},
        (28, "gru"): {"color": "#1565C0", "marker": "o"},
        (28, "rnn"): {"color": "#EF6C00", "marker": "s"},
    }

    for run in runs:
        mk = _model_key(run)
        key = (run.p, mk)
        sty = style_by_key[key]
        df = load_metrics_df(run)
        label = f"{mk.upper()} $p={run.p}$"
        ax.plot(
            df["epoch"],
            df["val_acc"],
            color=sty["color"],
            marker=sty["marker"],
            markersize=3,
            linewidth=2.0,
            markevery=1,
            alpha=0.9,
            label=label,
        )
        if run.best_epoch is not None and run.best_val is not None:
            ax.plot(
                run.best_epoch,
                run.best_val,
                marker="*",
                markersize=12,
                color=sty["color"],
                markeredgecolor="black",
                markeredgewidth=0.5,
                zorder=5,
            )

    ax.set_title(
        "Standard baseline training curves (canonical fair pairs)", fontsize=12, fontweight="bold"
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_all_learning_curves(out_path: Path) -> None:
    """One subplot per thesis group; all ART runs in that group."""
    runs = load_suite_runs(phase="ART")
    groups = ["final", "fashion", "trainaug"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, grp in zip(axes, groups, strict=False):
        ax.set_title(grp.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation accuracy")
        ax.set_ylim(0.08, 1.0)
        ax.grid(True, alpha=0.3)
        for run in runs:
            if run.group != grp:
                continue
            _plot_run_curve(ax, run, label=short_run_label(run.run_id))
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("All standard-baseline runs (thesis suite)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_summary_bar(out_path: Path) -> None:
    """Horizontal bars with in-bar labels (readable; no clipped right-side text)."""
    runs = sorted(load_suite_runs(phase="ART"), key=lambda r: (r.group, r.p, r.run_id))
    labels = [short_run_label(r.run_id) for r in runs]
    vals = [(r.best_val or 0.0) * 100 for r in runs]
    epochs = [r.best_epoch or 0 for r in runs]
    colors = [COLORS[_model_key(r)] for r in runs]

    fig_h = max(5.5, 0.38 * len(runs))
    fig, ax = plt.subplots(figsize=(8.5, fig_h))
    y = np.arange(len(runs))
    bars = ax.barh(y, vals, color=colors, edgecolor="0.25", linewidth=0.5, height=0.72)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Best validation accuracy (%)")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.25, zorder=0)
    ax.set_axisbelow(True)

    for bar, val, ep in zip(bars, vals, epochs, strict=False):
        cy = bar.get_y() + bar.get_height() / 2
        label = f"{val:.1f}%  (ep {ep})"
        if val >= 18:
            ax.text(
                val - 1.2,
                cy,
                label,
                ha="right",
                va="center",
                fontsize=7,
                color="white",
                fontweight="bold",
                zorder=4,
            )
        else:
            ax.text(
                val + 1.0,
                cy,
                label,
                ha="left",
                va="center",
                fontsize=7,
                color="0.15",
                zorder=4,
            )

    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor=COLORS["gru"], edgecolor="0.25", label="GRU"),
            Patch(facecolor=COLORS["rnn"], edgecolor="0.25", label="RNN"),
        ],
        loc="upper right",
        fontsize=8,
        framealpha=0.95,
    )
    ax.set_title("Standard baselines: all thesis-suite runs", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.32, right=0.98, top=0.94, bottom=0.08)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def main() -> None:
    MEMORIA_FIGURES.mkdir(parents=True, exist_ok=True)
    n = len(load_suite_runs(phase="ART"))
    print(f"Thesis-suite ART runs: {n}")
    plot_canonical_learning_curves(MEMORIA_FIGURES / "artificial_learning_curves.png")
    plot_all_learning_curves(MEMORIA_FIGURES / "artificial_learning_curves_all.png")
    plot_summary_bar(MEMORIA_FIGURES / "artificial_summary_bar.png")
    print("Done.")


if __name__ == "__main__":
    main()
