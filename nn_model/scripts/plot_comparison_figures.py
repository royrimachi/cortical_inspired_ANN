#!/usr/bin/env python3
"""Generate side-by-side Bio vs standard comparison figures for the thesis overview."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import csv

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from export_results_synthesis_tables import (  # noqa: E402
    FAIR_P14,
    FAIR_P28,
    FASHION_P14,
    FASHION_P28,
    RANDOM_CONN,
    TRAINAUG,
)
from nn_model.run_layout import resolve_run_dir  # noqa: E402
from thesis_suite_figures import MEMORIA_FIGURES  # noqa: E402

STYLE = {
    "bio": {"color": "#1565C0", "ls": "-", "label": "Bio"},
    "standard": {"color": "#E65100", "ls": "--", "label": "Standard"},
}

CONN_COLORS = {
    "brain": "#1565C0",
    "random": "#757575",
    "random_const_tau": "#00838F",
}


def _best_meta(run_id: str) -> dict:
    run_dir = resolve_run_dir(run_id, root=ROOT)
    if run_dir is None:
        raise FileNotFoundError(f"missing run dir: {run_id}")
    meta_path = run_dir / "best_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing best_meta.json: {run_id}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _val_acc(run_id: str) -> float:
    return float(_best_meta(run_id)["val_acc"])


def _metrics_rows(run_id: str) -> tuple[list[int], list[float]]:
    run_dir = resolve_run_dir(run_id, root=ROOT)
    if run_dir is None:
        raise FileNotFoundError(run_id)
    epochs: list[int] = []
    accs: list[float] = []
    with (run_dir / "metrics.csv").open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            epochs.append(int(row["epoch"]))
            accs.append(float(row["val_acc"]))
    return epochs, accs


def _plot_pair_curve(ax, run_id: str, *, side: str, label: str) -> None:
    st = STYLE[side]
    epochs, accs = _metrics_rows(run_id)
    ax.plot(
        epochs,
        accs,
        color=st["color"],
        linestyle=st["ls"],
        linewidth=2,
        label=label,
        alpha=0.9,
    )
    meta = _best_meta(run_id)
    ep, acc = int(meta["epoch"]), float(meta["val_acc"])
    ax.plot(ep, acc, marker="*", markersize=12, color=st["color"], markeredgecolor="k", zorder=5)


def plot_fair_pair_summary_bars(out_path: Path) -> None:
    pairs = [
        ("Bio GRU", 28, FAIR_P28["gru"]),
        ("Bio RNN", 28, FAIR_P28["rnn"]),
        ("Bio GRU", 14, FAIR_P14["gru"]),
        ("Bio RNN", 14, FAIR_P14["rnn"]),
    ]
    labels = [f"{fam}\n$p={p}$" for fam, p, _ in pairs]
    x = np.arange(len(pairs))
    width = 0.36
    bio_vals = [_val_acc(m["bio"]) for _, _, m in pairs]
    std_vals = [_val_acc(m["art"]) for _, _, m in pairs]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(
        x - width / 2,
        bio_vals,
        width,
        label=STYLE["bio"]["label"],
        color=STYLE["bio"]["color"],
        edgecolor="0.25",
    )
    ax.bar(
        x + width / 2,
        std_vals,
        width,
        label=STYLE["standard"]["label"],
        color=STYLE["standard"]["color"],
        edgecolor="0.25",
        alpha=0.85,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Best validation accuracy")
    ax.set_ylim(0.85, 0.98)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right")

    for i, (bv, sv) in enumerate(zip(bio_vals, std_vals, strict=False)):
        delta = bv - sv
        ymax = max(bv, sv)
        ax.annotate(
            f"{delta:+.4f}",
            (i, ymax + 0.002),
            ha="center",
            va="bottom",
            fontsize=8,
            color="0.2",
        )

    ax.set_title("Clean p-MNIST: Bio vs standard matched pairs", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fair_pair_curves_grid(out_path: Path) -> None:
    panels = [
        ("Bio GRU", 28, 28, FAIR_P28["gru"]),
        ("Bio GRU", 14, 56, FAIR_P14["gru"]),
        ("Bio RNN", 28, 28, FAIR_P28["rnn"]),
        ("Bio RNN", 14, 56, FAIR_P14["rnn"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for ax, (fam, p, t, mapping) in zip(axes.flat, panels, strict=False):
        _plot_pair_curve(ax, mapping["bio"], side="bio", label="Bio")
        _plot_pair_curve(ax, mapping["art"], side="standard", label="Standard")
        ax.set_title(f"{fam}, $p={p}$, $T={t}$", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0.05, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    axes[0, 0].set_ylabel("Validation accuracy")
    axes[1, 0].set_ylabel("Validation accuracy")
    fig.suptitle(
        "Learning curves: Bio vs standard (matched $N_{\\mathrm{grad}}$)", fontweight="bold", y=1.01
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def _plot_bio_std_pair_bars(
    ax,
    *,
    pairs: list[tuple[str, dict]],
    title: str,
    ylim: tuple[float, float],
    show_ylabel: bool = True,
    show_legend: bool = True,
) -> None:
    x = np.arange(len(pairs))
    width = 0.36
    bio = [_val_acc(m["bio"]) for _, m in pairs]
    std = [_val_acc(m["art"]) for _, m in pairs]
    ax.bar(x - width / 2, bio, width, color=STYLE["bio"]["color"], label="Bio", edgecolor="0.25")
    ax.bar(
        x + width / 2,
        std,
        width,
        color=STYLE["standard"]["color"],
        label="Standard",
        edgecolor="0.25",
        alpha=0.85,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in pairs], fontsize=8)
    ax.set_ylim(*ylim)
    if show_ylabel:
        ax.set_ylabel("Validation accuracy")
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    if show_legend:
        ax.legend(fontsize=8, loc="best")


def plot_bio_std_stress_panel(out_path: Path) -> None:
    """Bio vs standard only: Fashion transfer + train-time stress (no random-conn)."""
    fig = plt.figure(figsize=(11, 7))
    ax_fashion = fig.add_subplot(2, 1, 1)
    ax_gru = fig.add_subplot(2, 2, 3)
    ax_rnn = fig.add_subplot(2, 2, 4)

    fashion_pairs = [
        ("GRU $p{=}28$", FASHION_P28["gru"]),
        ("RNN $p{=}28$", FASHION_P28["rnn"]),
        ("GRU $p{=}14$", FASHION_P14["gru"]),
        ("RNN $p{=}14$", FASHION_P14["rnn"]),
    ]
    _plot_bio_std_pair_bars(
        ax_fashion,
        pairs=fashion_pairs,
        title="(a) Fashion-MNIST transfer",
        ylim=(0.75, 0.90),
        show_legend=True,
    )

    conditions = ["baseline", "noise", "drop"]
    cond_labels = ["Clean", "Noise", "Dropout"]
    for ax, fam, fam_label in ((ax_gru, "gru", "GRU"), (ax_rnn, "rnn", "RNN")):
        pairs = [
            (
                lbl,
                {
                    "bio": TRAINAUG[fam]["bio_base" if c == "baseline" else f"bio_{c}"],
                    "art": TRAINAUG[fam]["art_base" if c == "baseline" else f"art_{c}"],
                },
            )
            for lbl, c in zip(cond_labels, conditions, strict=False)
        ]
        _plot_bio_std_pair_bars(
            ax,
            pairs=pairs,
            title=f"(b) Train-time stress — Bio {fam_label} ($p=28$)",
            ylim=(0.65, 1.0),
            show_ylabel=(fam == "gru"),
            show_legend=(fam == "gru"),
        )

    fig.suptitle("Bio vs standard: transfer and train-time stress", fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_random_conn_bars(out_path: Path) -> None:
    """Brain vs random-matched — Bio models only (no const-tau)."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    conn_labels = ["Brain (O1)", "Random matched"]
    conn_keys = ["brain", "random"]
    x = np.arange(len(conn_keys))
    width = 0.5

    for ax, fam, fam_label in zip(axes, ("gru", "rnn"), ("Bio GRU", "Bio RNN"), strict=False):
        vals = [_val_acc(RANDOM_CONN[fam][key]) for key in conn_keys]
        colors = [CONN_COLORS[k] for k in conn_keys]
        ax.bar(x, vals, width, color=colors, edgecolor="0.25")
        ax.set_xticks(x)
        ax.set_xticklabels(conn_labels, fontsize=9)
        ax.set_ylim(0.93, 0.96)
        ax.set_title(fam_label, fontweight="bold", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        for xi, val in zip(x, vals, strict=False):
            ax.annotate(
                f"{val:.4f}",
                (xi, val),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 2),
                textcoords="offset points",
            )

    axes[0].set_ylabel("Validation accuracy ($p=28$)")
    fig.suptitle("Connectivity ablation: brain vs random-matched wiring", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    MEMORIA_FIGURES.mkdir(parents=True, exist_ok=True)
    plot_fair_pair_summary_bars(MEMORIA_FIGURES / "fair_pair_summary_bars.png")
    plot_fair_pair_curves_grid(MEMORIA_FIGURES / "fair_pair_curves_grid.png")
    plot_bio_std_stress_panel(MEMORIA_FIGURES / "stress_comparisons_panel.png")
    plot_random_conn_bars(MEMORIA_FIGURES / "random_conn_comparison_bars.png")
    print(
        "Comparison figures (bars, curves, stress, random-conn) done. Run export_chapter9_analysis.py for prefix grid."
    )


if __name__ == "__main__":
    main()
