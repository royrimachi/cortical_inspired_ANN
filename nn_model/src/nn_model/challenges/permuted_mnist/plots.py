"""Plotting helpers for p-MNIST training runs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot_training_csv(csv_path: Path, out_path: Path | None = None) -> Path:
    csv_path = csv_path.expanduser().resolve()
    epochs, train_loss, train_acc, val_acc = [], [], [], []
    with csv_path.open(newline="") as fp:
        r = csv.DictReader(fp)
        for row in r:
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            train_acc.append(float(row["train_acc"]))
            val_acc.append(float(row["val_acc"]))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, label="train_loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].set_title("p-MNIST training loss")

    axes[1].plot(epochs, train_acc, label="train_acc")
    axes[1].plot(epochs, val_acc, label="val_acc")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    axes[1].set_title("p-MNIST accuracy")

    fig.tight_layout()
    out = out_path or csv_path.with_name("pmnist_training.png")
    out = out.expanduser().resolve()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
