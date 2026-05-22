"""Plotting helpers for whisker-frequency challenge."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot_training_csv(csv_path: Path, out_png: Path) -> None:
    epochs: list[int] = []
    stages: list[int] = []
    losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] | None = None
    with csv_path.open() as fp:
        r = csv.DictReader(fp)
        fieldnames = r.fieldnames or []
        has_val = "val_acc" in fieldnames
        val_accs = [] if has_val else None
        for row in r:
            epochs.append(int(row["epoch"]))
            stages.append(int(row["stage"]))
            if "train_loss" in row:
                losses.append(float(row["train_loss"]))
            else:
                losses.append(float(row["loss"]))
            if "train_acc" in row:
                train_accs.append(float(row["train_acc"]))
            else:
                train_accs.append(float(row["acc"]))
            if has_val and val_accs is not None:
                val_accs.append(float(row["val_acc"]))
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(epochs, losses, color="C0", label="train_loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="C0")
    ax2 = ax1.twinx()
    ax2.plot(epochs, train_accs, color="C1", label="train_acc", alpha=0.7)
    if val_accs is not None:
        ax2.plot(epochs, val_accs, color="C2", label="val_acc", linewidth=2)
    ax2.set_ylabel("accuracy", color="C1")
    ax2.set_ylim(0.0, 1.05)
    ax2.axhline(0.5, color="0.5", linestyle="--", linewidth=0.8)
    ax1.set_title("Whisker frequency training")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_psychometric(points: list[tuple[float, float]], out_png: Path, *, title: str) -> None:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, marker="o")
    ax.axhline(0.5, color="0.5", linestyle="--", linewidth=1)
    ax.set_xlabel("Δf (Hz) between class0 and class1")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(title)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
