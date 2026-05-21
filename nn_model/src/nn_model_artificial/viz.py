"""Plotting for artificial runs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


def load_metrics_df(run_dir: Path) -> pd.DataFrame:
    path = Path(run_dir).expanduser().resolve() / "metrics.csv"
    return pd.read_csv(path, na_values=["", "nan"])


def plot_training_curves(df: pd.DataFrame, *, title: str = "Artificial GRU training") -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = df["epoch"].astype(int)
    if df["train_loss"].notna().any():
        tr = df[df["train_loss"].notna()]
        axes[0].plot(tr["epoch"], tr["train_loss"], "o-", label="train_loss")
    axes[0].plot(epochs, df["val_loss"], "s--", label="val_loss")
    axes[0].legend()
    axes[0].set_xlabel("epoch")
    axes[0].set_title("Loss")
    if df["train_acc"].notna().any():
        tr = df[df["train_acc"].notna()]
        axes[1].plot(tr["epoch"], tr["train_acc"], "o-", label="train_acc")
    axes[1].plot(epochs, df["val_acc"], "s--", label="val_acc")
    axes[1].legend()
    axes[1].set_xlabel("epoch")
    axes[1].set_title("Accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
