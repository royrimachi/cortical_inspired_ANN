"""Visualization helpers for V2 training runs and cortical weight inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure

from nn_model_biological.common.dense_gates import DenseGateStack
from nn_model_biological.common.leak import build_leak_alpha_per_unit
from nn_model_biological.common.task_model import PMNISTBioModel
from nn_model_biological.config import BioCellConfig
from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell

GateName = Literal["r", "z", "h"]

__all__ = [
    "load_metrics_df",
    "plot_training_curves",
    "plastic_increment",
    "gate_weight_decomposition",
    "downsample_matrix",
    "downsample_routed_columns",
    "plot_weight_panels",
    "plot_gate_biases",
    "gate_bias_dataframe",
    "audit_dale_per_source_column",
    "audit_cell_dale_all_gates",
    "count_trainable_parameters",
    "trainable_parameter_dataframe",
    "summarize_trainable_by_module",
    "describe_alpha_leak",
    "plot_parameter_summary",
    "plot_alpha_histogram",
]


def load_metrics_df(run_dir: Path) -> pd.DataFrame:
    """Load metrics.csv from a V2 run directory."""
    path = Path(run_dir).expanduser().resolve() / "metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    return pd.read_csv(path, na_values=["", "nan"])


def plot_training_curves(df: pd.DataFrame, *, title: str = "V2 training") -> Figure:
    """Plot train/val loss and accuracy; epoch 0 may have NaN train columns."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = df["epoch"].astype(int)

    if "train_loss" in df.columns and df["train_loss"].notna().any():
        tr = df[df["train_loss"].notna()]
        axes[0].plot(tr["epoch"], tr["train_loss"], "o-", label="train_loss")
    axes[0].plot(epochs, df["val_loss"], "s--", label="val_loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].set_title("Loss")
    axes[0].grid(True, alpha=0.3)

    if "train_acc" in df.columns and df["train_acc"].notna().any():
        tr = df[df["train_acc"].notna()]
        axes[1].plot(tr["epoch"], tr["train_acc"], "o-", label="train_acc")
    axes[1].plot(epochs, df["val_acc"], "s--", label="val_acc")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    axes[1].set_title("Accuracy")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


@torch.no_grad()
def plastic_increment(stack: DenseGateStack) -> torch.Tensor:
    """Masked plastic increment: M_dense * (λ * softplus(δ) * Σ)."""
    plastic = stack.lambda_ * F.softplus(stack.delta_theta) * stack.Sigma_dense
    return stack.M_dense * plastic


@torch.no_grad()
def gate_weight_decomposition(
    cell: CorticallyGatedResidualGRUCell,
    gate: GateName,
) -> dict[str, torch.Tensor]:
    """Decompose one gate stack into W_bio, incW (formula), W_eff, diff_masked."""
    stack: DenseGateStack = getattr(cell, f"gates_{gate}")
    w_bio = stack.W_bio
    inc_w = plastic_increment(stack)
    w_eff = stack.effective_W()
    diff_masked = (w_eff - w_bio) * stack.M_dense
    return {
        "W_bio": w_bio,
        "incW": inc_w,
        "W_eff": w_eff,
        "diff_masked": diff_masked,
        "M_dense": stack.M_dense,
    }


def downsample_matrix(
    W: torch.Tensor | np.ndarray,
    size: int = 128,
    *,
    mode: Literal["area", "nearest"] = "area",
) -> np.ndarray:
    """Resize H×H matrix to size×size (area: block energy; nearest: hard boundaries)."""
    if isinstance(W, np.ndarray):
        t = torch.from_numpy(W.astype(np.float32))
    else:
        t = W.detach().float().cpu()
    if t.dim() != 2:
        raise ValueError(f"expected 2D matrix, got shape {tuple(t.shape)}")
    h, w = int(t.shape[0]), int(t.shape[1])
    if h == size and w == size:
        return t.numpy()
    x = t.unsqueeze(0).unsqueeze(0)
    y = F.interpolate(x, size=(size, size), mode=mode)
    return y[0, 0].numpy()


def downsample_routed_columns(
    data: np.ndarray,
    col_mask: np.ndarray | torch.Tensor,
    size: int = 128,
) -> np.ndarray:
    """Area-downsample data, then zero pixels outside a nearest-downsampled column mask."""
    col = np.asarray(col_mask, dtype=np.float32).reshape(-1)
    if col.shape[0] != data.shape[1]:
        raise ValueError(f"col_mask length {col.shape[0]} != data width {data.shape[1]}")
    mask_2d = np.broadcast_to(col.reshape(1, -1), data.shape)
    ds = downsample_matrix(data, size=size, mode="area")
    mask_ds = downsample_matrix(mask_2d, size=size, mode="nearest")
    return ds * (mask_ds > 0.5)


def _fro_norm(a: np.ndarray) -> float:
    return float(np.linalg.norm(a, ord="fro"))


def _offsets_numpy(offsets: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(offsets, np.ndarray):
        return offsets.astype(np.int64)
    return offsets.detach().cpu().numpy().astype(np.int64)


@torch.no_grad()
def audit_dale_per_source_column(
    stack: DenseGateStack,
    offsets: torch.Tensor | np.ndarray,
    src_labels: list[str],
    *,
    gate: str = "r",
    tol: float = 1e-6,
) -> pd.DataFrame:
    """Check Dale consistency per source bin on W_bio, plastic incW, and W_eff.

    Dale's rule (implementation): all active synapses from source bin ``s`` must share
    the same sign. ``W_bio`` is pre-signed at prep; plastic uses ``Σ`` every forward;
    ``W_eff = M ⊙ (W_bio + incW)``. Violations on ``W_eff`` mean the sum flipped sign
    on an edge (plastic magnitude dominated frozen bio).
    """
    off = _offsets_numpy(offsets)
    w_bio = stack.W_bio
    inc_w = plastic_increment(stack)
    w_eff = stack.effective_W()
    m = stack.M_dense
    rows: list[dict[str, Any]] = []

    for s, lab in enumerate(src_labels):
        s0, s1 = int(off[s]), int(off[s + 1])
        if s1 <= s0:
            continue
        expected = float(stack.Sigma_dense[0, s0].item())
        active = m[:, s0:s1] > 0.5
        n_active = int(active.sum().item())
        if n_active == 0:
            rows.append(
                {
                    "gate": gate,
                    "bin": s,
                    "label": lab,
                    "expected_sign": expected,
                    "n_active": 0,
                    "viol_W_bio": 0,
                    "viol_incW": 0,
                    "viol_W_eff": 0,
                    "max_abs_W_eff": 0.0,
                }
            )
            continue

        def _count_viol(
            w_block: torch.Tensor,
            active: torch.Tensor = active,
            expected: float = expected,
        ) -> int:
            vals = w_block[active]
            wrong_sign = (vals * expected) < -tol
            significant = vals.abs() > tol
            return int((wrong_sign & significant).sum().item())

        viol_bio = _count_viol(w_bio[:, s0:s1])
        viol_inc = _count_viol(inc_w[:, s0:s1])
        viol_eff = _count_viol(w_eff[:, s0:s1])
        max_eff = float(w_eff[:, s0:s1][active].abs().max().item())

        rows.append(
            {
                "gate": gate,
                "bin": s,
                "label": lab,
                "expected_sign": expected,
                "n_active": n_active,
                "viol_W_bio": viol_bio,
                "viol_incW": viol_inc,
                "viol_W_eff": viol_eff,
                "max_abs_W_eff": max_eff,
            }
        )
    return pd.DataFrame(rows)


@torch.no_grad()
def audit_cell_dale_all_gates(
    cell: CorticallyGatedResidualGRUCell,
    src_labels: list[str],
    *,
    tol: float = 1e-6,
) -> pd.DataFrame:
    """Run :func:`audit_dale_per_source_column` for gates r, z, h."""
    parts: list[pd.DataFrame] = []
    for gate in ("r", "z", "h"):
        stack: DenseGateStack = getattr(cell, f"gates_{gate}")
        parts.append(
            audit_dale_per_source_column(
                stack,
                cell.offsets,
                src_labels,
                gate=gate,
                tol=tol,
            )
        )
    return pd.concat(parts, ignore_index=True)


def plot_weight_panels(
    w_bio: torch.Tensor,
    inc_w: torch.Tensor,
    w_eff: torch.Tensor,
    *,
    gate: str = "r",
    downsample: int = 128,
    title: str | None = None,
) -> Figure:
    """Three-panel heatmap: W_bio, |incW|, W_eff (area-downsampled)."""
    panels = [
        ("W_bio", w_bio.detach().float().cpu().numpy()),
        ("|incW|", inc_w.detach().float().cpu().abs().numpy()),
        ("W_eff", w_eff.detach().float().cpu().numpy()),
    ]
    norms = {name: _fro_norm(arr) for name, arr in panels}
    reconfig_pct = 100.0 * norms["|incW|"] / max(norms["W_bio"], 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (name, arr) in zip(axes, panels, strict=False):
        ds = downsample_matrix(arr, size=downsample)
        vmax = np.percentile(np.abs(ds), 99.5) if np.any(ds) else 1.0
        if name == "|incW|":
            im = ax.imshow(ds, cmap="magma", aspect="equal")
        else:
            im = ax.imshow(ds, cmap="viridis", aspect="equal", vmin=-vmax, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"{name}  ‖·‖_F={norms[name]:.3f}")
        ax.set_xticks([])
        ax.set_yticks([])

    sup = title or f"Gate '{gate}' weights (downsampled {downsample}×{downsample})"
    fig.suptitle(
        f"{sup}\nReconfiguration index: {reconfig_pct:.2f}%  (‖incW‖_F / ‖W_bio‖_F)",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


@torch.no_grad()
def gate_bias_dataframe(
    cell: CorticallyGatedResidualGRUCell,
    src_labels: list[str],
) -> pd.DataFrame:
    """Per-bin mean of b_r, b_z, b_h (table for notebooks)."""
    off = _offsets_numpy(cell.offsets)
    rows: list[dict[str, Any]] = []
    for s, lab in enumerate(src_labels):
        s0, s1 = int(off[s]), int(off[s + 1])
        if s1 <= s0:
            continue
        rows.append(
            {
                "bin": lab,
                "mean_b_r": float(cell.b_r[s0:s1].mean().item()),
                "mean_b_z": float(cell.b_z[s0:s1].mean().item()),
                "mean_b_h": float(cell.b_h[s0:s1].mean().item()),
                "n_units": s1 - s0,
            }
        )
    return pd.DataFrame(rows)


@torch.no_grad()
def plot_gate_biases(
    cell: CorticallyGatedResidualGRUCell,
    src_labels: list[str],
    *,
    title: str | None = None,
) -> Figure:
    """Per-bin mean of $b_r$, $b_z$, $b_h$ across units in each source bin."""
    df = gate_bias_dataframe(cell, src_labels)
    gates = ("r", "z", "h")
    col_map = {"r": "mean_b_r", "z": "mean_b_z", "h": "mean_b_h"}
    n_bins = len(df)
    means = np.zeros((len(gates), n_bins), dtype=np.float64)
    labels = df["bin"].tolist()
    for gi, g in enumerate(gates):
        means[gi] = df[col_map[g]].to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(n_bins)
    width = 0.25
    for gi, g in enumerate(gates):
        ax.bar(x + (gi - 1) * width, means[gi], width=width, label=f"$b_{g}$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("mean bias")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_title(title or "Gate biases (per-bin mean)")
    fig.tight_layout()
    return fig


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """Total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def trainable_parameter_dataframe(
    model: torch.nn.Module,
) -> pd.DataFrame:
    """One row per trainable parameter (requires_grad=True)."""
    rows: list[dict[str, Any]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        rows.append(
            {
                "name": name,
                "shape": str(tuple(p.shape)),
                "numel": int(p.numel()),
            }
        )
    return pd.DataFrame(rows)


def summarize_trainable_by_module(model: torch.nn.Module) -> pd.DataFrame:
    """Trainable counts by top-level module; sums to total trainable."""
    df = trainable_parameter_dataframe(model)
    if df.empty:
        return pd.DataFrame(columns=["module", "trainable_numel"])
    df = df.copy()
    df["module"] = df["name"].str.split(".").str[0]
    out = (
        df.groupby("module", as_index=False)["numel"]
        .sum()
        .rename(columns={"numel": "trainable_numel"})
        .sort_values("module")
    )
    total = int(out["trainable_numel"].sum())
    total_row = pd.DataFrame([{"module": "TOTAL", "trainable_numel": total}])
    return pd.concat([out, total_row], ignore_index=True)


def describe_alpha_leak(
    cell: CorticallyGatedResidualGRUCell,
    src_labels: list[str],
    cell_cfg: BioCellConfig | None = None,
) -> pd.DataFrame:
    """Per-bin leak α: configured default vs values stored in cell.alpha buffer."""
    cfg = cell_cfg or cell.cfg
    n_per = cell.n_per_bin.cpu()
    dev = cell.alpha.device
    dtype = cell.alpha.dtype
    if not cfg.leak_enabled:
        default = torch.ones(int(n_per.sum()), device=dev, dtype=dtype)
    else:
        default = build_leak_alpha_per_unit(
            n_per,
            src_labels,
            device=dev,
            dtype=dtype,
            leak_enabled=True,
            dt_ms=cfg.dt_ms,
        )
    alpha = cell.alpha.detach().cpu()
    default_cpu = default.cpu()
    rows: list[dict[str, Any]] = []
    offsets = cell.offsets.cpu().numpy()
    for b, lab in enumerate(src_labels):
        s0, s1 = int(offsets[b]), int(offsets[b + 1])
        a_bin = alpha[s0:s1]
        d_bin = default_cpu[s0:s1]
        rows.append(
            {
                "bin": b,
                "label": lab,
                "n_units": s1 - s0,
                "alpha_default": float(d_bin[0].item()) if s1 > s0 else float("nan"),
                "alpha_min": float(a_bin.min().item()) if s1 > s0 else float("nan"),
                "alpha_max": float(a_bin.max().item()) if s1 > s0 else float("nan"),
                "leak_enabled": cfg.leak_enabled,
                "dt_ms": cfg.dt_ms,
            }
        )
    return pd.DataFrame(rows)


def plot_parameter_summary(model: PMNISTBioModel | torch.nn.Module) -> tuple[Figure, pd.DataFrame]:
    """Compact trainable summary figure (module breakdown only)."""
    n_train = count_trainable_parameters(model)
    by_mod = summarize_trainable_by_module(model)
    lines = [f"Total trainable: {n_train:,}"]
    for _, row in by_mod.iterrows():
        if row["module"] == "TOTAL":
            continue
        lines.append(f"  {row['module']}: {int(row['trainable_numel']):,}")
    lines.append(
        f"  (module rows sum to {int(by_mod.loc[by_mod['module'] == 'TOTAL', 'trainable_numel'].iloc[0]):,})"
    )

    fig, ax = plt.subplots(figsize=(6, 1.2 + 0.22 * max(len(by_mod) - 1, 1)))
    ax.axis("off")
    ax.text(0.02, 0.95, "\n".join(lines), va="top", fontsize=10, family="monospace")
    ax.set_title("Trainable parameter count by module")
    fig.tight_layout()
    return fig, trainable_parameter_dataframe(model)


def plot_alpha_histogram(
    model: PMNISTBioModel,
    src_labels: list[str],
    *,
    title: str = "Leak coefficients α per unit",
) -> Figure:
    """Histogram of cell.alpha colored by source bin."""
    cell = model.cell
    alpha = cell.alpha.detach().cpu().numpy()
    offsets = cell.offsets.cpu().numpy()
    n_per = cell.n_per_bin.cpu().numpy()
    bin_idx = np.zeros(len(alpha), dtype=np.int64)
    for b in range(len(n_per)):
        s0, s1 = int(offsets[b]), int(offsets[b + 1])
        bin_idx[s0:s1] = b

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = plt.cm.tab10(np.linspace(0, 1, len(src_labels)))
    for b, lab in enumerate(src_labels):
        mask = bin_idx == b
        if not mask.any():
            continue
        ax.hist(
            alpha[mask],
            bins=20,
            alpha=0.6,
            label=f"{b:02d} {lab}",
            color=colors[b % len(colors)],
        )
    ax.set_xlabel("α")
    ax.set_ylabel("count")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
