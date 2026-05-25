#!/usr/bin/env python3
"""Generate thesis figures from the artificial baseline training runs.

Reads metrics.csv files from runs/artificial/ and produces:
  - artificial_learning_curves.png  (2x2 grid of val_acc vs epoch)
  - artificial_summary_bar.png      (grouped bar chart of best val_acc)

Saves to TFG/memoria/figures/ for LaTeX inclusion.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
RUNS_DIR = ROOT / "runs" / "artificial"
THESIS_FIG_DIR = ROOT.parent.parent / "memoria" / "figures"

MANIFEST = sorted(RUNS_DIR.glob("grid_manifest_*.json"))[-1]


def _load_manifest(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _load_csv(csv_path: Path) -> dict[str, list[float]]:
    cols: dict[str, list[float]] = {}
    with open(csv_path) as f:
        header = f.readline().strip().split(",")
        for h in header:
            cols[h] = []
        for line in f:
            vals = line.strip().split(",")
            for h, v in zip(header, vals):
                cols[h].append(float(v) if v else float("nan"))
    return cols


def plot_learning_curves(manifest: dict, out_path: Path) -> None:
    runs = manifest["runs"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=True)

    grid = {
        (16, "A"): axes[0, 0],
        (16, "B"): axes[0, 1],
        (28, "A"): axes[1, 0],
        (28, "B"): axes[1, 1],
    }

    for key, ax in grid.items():
        p, match = key
        ax.set_title(f"p={p}, {match}-match", fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation accuracy")
        ax.set_ylim(0.08, 1.0)
        ax.grid(True, alpha=0.3)

    colors = {"gru": "#2196F3", "rnn": "#FF9800"}
    markers = {"gru": "o", "rnn": "s"}

    for run in runs:
        p = run["pixels_per_step"]
        match = run["match"]
        model = run["model_type"]
        best_epoch = run["best_epoch"]
        epochs_completed = run["epochs_completed"]
        best_val = run["best_val_acc"]

        csv_path = ROOT / run["output_dir"] / "metrics.csv"
        if not csv_path.exists():
            continue

        data = _load_csv(csv_path)
        epochs = [int(e) for e in data["epoch"]]
        val_acc = data["val_acc"]

        ax = grid[(p, match)]
        label = f"{model.upper()} (H={run['hidden_size']})"
        ax.plot(
            epochs, val_acc,
            color=colors[model], marker=markers[model],
            markersize=3, linewidth=1.5, label=label, alpha=0.85,
        )
        ax.axvline(
            best_epoch, color=colors[model], linestyle="--",
            alpha=0.5, linewidth=1,
        )
        ax.plot(
            best_epoch, best_val, marker="*",
            markersize=14, color=colors[model],
            markeredgecolor="black", markeredgewidth=0.5,
            zorder=5,
        )
        ax.annotate(
            f"{best_val*100:.1f}%",
            (best_epoch, best_val),
            textcoords="offset points", xytext=(8, -12),
            fontsize=8, color=colors[model], fontweight="bold",
        )

    for ax in axes.flat:
        ax.legend(fontsize=9, loc="lower right")

    fig.suptitle(
        "Engineering Baseline Training Curves (early stopping, patience=20)",
        fontsize=13, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_summary_bar(manifest: dict, out_path: Path) -> None:
    runs = manifest["runs"]

    groups = {}
    for run in runs:
        key = (run["pixels_per_step"], run["match"])
        if key not in groups:
            groups[key] = {}
        groups[key][run["model_type"]] = run

    fig, ax = plt.subplots(figsize=(10, 5))

    labels = []
    gru_vals = []
    rnn_vals = []
    gru_epochs = []
    rnn_epochs = []

    for (p, match) in sorted(groups.keys()):
        labels.append(f"p={p}\n{match}-match")
        g = groups[(p, match)]
        gru_vals.append(g["gru"]["best_val_acc"] * 100)
        rnn_vals.append(g["rnn"]["best_val_acc"] * 100)
        gru_epochs.append(g["gru"]["best_epoch"])
        rnn_epochs.append(g["rnn"]["best_epoch"])

    x = np.arange(len(labels))
    width = 0.32

    bars_gru = ax.bar(x - width / 2, gru_vals, width, label="GRU",
                      color="#2196F3", edgecolor="black", linewidth=0.5)
    bars_rnn = ax.bar(x + width / 2, rnn_vals, width, label="Elman RNN",
                      color="#FF9800", edgecolor="black", linewidth=0.5)

    for bar, val, ep in zip(bars_gru, gru_vals, gru_epochs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}%\nep {ep}", ha="center", va="bottom", fontsize=8)
    for bar, val, ep in zip(bars_rnn, rnn_vals, rnn_epochs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}%\nep {ep}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Best validation accuracy (%)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(90, 100)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(
        "Engineering Baselines: Best Validation Accuracy (with early stopping)",
        fontsize=12, fontweight="bold",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def main() -> None:
    THESIS_FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading manifest: {MANIFEST}")
    manifest = _load_manifest(MANIFEST)
    print(f"  {manifest['summary']['completed']} completed runs")

    plot_learning_curves(
        manifest, THESIS_FIG_DIR / "artificial_learning_curves.png"
    )
    plot_summary_bar(
        manifest, THESIS_FIG_DIR / "artificial_summary_bar.png"
    )
    print("Done.")


if __name__ == "__main__":
    main()
