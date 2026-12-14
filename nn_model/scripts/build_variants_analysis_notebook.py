#!/usr/bin/env python3
"""Generate notebooks/18_gru_bio_p28_variants_analysis.ipynb."""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "18_gru_bio_p28_variants_analysis.ipynb"

RUNS = {
    "baseline": "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
    "no_dale_plastic": "gru_bio_H512_p28_fixedk_pure_builtin_baseline_no_dale_plastic",
    "shared_weff": "gru_bio_H512_p28_fixedk_pure_builtin_baseline_shared_weff",
}


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}


def code(s: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": s.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


cells = [
    md(
        """# GRU-bio p28 structural variants — analysis

Two **post-hoc** ablations at $p{=}28$, $T{=}28$ (same hyperparameters as the gated GRU baseline):

1. **No plastic Dale** — plastic increments omit the Dale sign map on $\\Delta\\Theta$ (frozen $W_{\\mathrm{bio}}$ unchanged).
2. **Shared recurrent stack** — one `DenseGateStack` for all gates instead of three independent stacks.

This notebook reports training outcomes, **two parameter interpretations** (below), and how recurrent weights moved relative to frozen $W_{\\mathrm{bio}}$ and relative to the trained baseline checkpoint.

### Two ways to count parameters

| Interpretation | What it counts | Role in this thesis |
|----------------|----------------|---------------------|
| **Trainable (optimizer storage)** | Every tensor with `requires_grad=True` that the optimizer updates — including mask-dead plasticity slots, gate biases, thalamus, readout. | Raw model size; larger than what actually drives learning because unused mask entries still sit in tensors. |
| **Gradient-active ($N_{\\mathrm{grad}}$)** | Parameters that **structurally affect the forward pass** and receive meaningful gradients: plastic edges where $M_{ij}>0$ with the correct presynaptic column per gate, plus active thalamus, readout, and gate biases. | Used to **match engineering baselines** (Section on parameter ledger in the thesis); mask-dead plasticity slots are excluded. |

We report both counts explicitly. The thesis does **not** use legacy shorthand labels “A” and “B”."""
    ),
    code(
        """from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display

ROOT = Path.cwd().resolve()
if not (ROOT / "src" / "nn_model").is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "notebooks" / "lib"))

from nn_model.benchmark.param_ledger import ledger_cortical
from nn_model.run_layout import resolve_run_dir
from nn_model_biological.common.eval import load_model_from_run
from nn_model_biological.common.viz import (
    audit_cell_dale_all_gates,
    load_metrics_df,
    plot_weight_panels,
    summarize_trainable_by_module,
    trainable_parameter_dataframe,
)
from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell
from nn_model_biological.common.dense_gates import DenseGateStack

RUNS = {
    "baseline": "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
    "no_dale_plastic": "gru_bio_H512_p28_fixedk_pure_builtin_baseline_no_dale_plastic",
    "shared_weff": "gru_bio_H512_p28_fixedk_pure_builtin_baseline_shared_weff",
}
FIG_DIR = (ROOT.parent.parent / "memoria" / "figures").resolve()
FIG_DIR.mkdir(parents=True, exist_ok=True)
"""
    ),
    code(
        """def run_dir(label: str) -> Path:
    rid = RUNS[label]
    d = resolve_run_dir(rid, root=ROOT)
    if d is None:
        raise FileNotFoundError(rid)
    for name in ("best_meta.json", "metrics.csv", "best_model.pt"):
        if not (d / name).is_file():
            raise FileNotFoundError(d / name)
    return d


def load_best_model(label: str, *, device: str = "cpu"):
    d = run_dir(label)
    model, cfg, dev, cache, perm, meta = load_model_from_run(d, device=device)
    model.eval()
    return model, cfg, meta, d


summary_rows = []
for label, rid in RUNS.items():
    d = run_dir(label)
    meta = json.loads((d / "best_meta.json").read_text(encoding="utf-8"))
    cfg_raw = json.loads((d / "config.json").read_text(encoding="utf-8"))
    cell_raw = cfg_raw.get("cell", {})
    summary_rows.append(
        {
            "label": label,
            "run_id": rid,
            "cell_type": cell_raw.get("cell_type", cfg_raw.get("cell_type")),
            "best_val_acc": meta["val_acc"],
            "best_epoch": meta["epoch"],
            "enforce_plastic_dale": cell_raw.get("enforce_plastic_dale", True),
            "share_recurrent_stack": cell_raw.get("share_recurrent_stack_across_gates", False),
        }
    )
summary_df = pd.DataFrame(summary_rows)
display(summary_df)"""
    ),
    code(
        """%matplotlib inline

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for label in RUNS:
    d = run_dir(label)
    df = load_metrics_df(d)
    ep = int(summary_df.loc[summary_df["label"] == label, "best_epoch"].iloc[0])
    axes[0].plot(df["epoch"], df["val_acc"], label=label, alpha=0.9)
    axes[0].axvline(ep, color=axes[0].lines[-1].get_color(), ls=":", lw=0.8)
    axes[1].plot(df["epoch"], df["val_loss"], label=label, alpha=0.9)
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Val accuracy"); axes[0].legend(fontsize=8)
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Val loss"); axes[1].legend(fontsize=8)
axes[0].set_title("Validation accuracy"); axes[1].set_title("Validation loss")
fig.suptitle("GRU-bio p28 variants vs baseline", fontsize=12)
fig.tight_layout()
fig.savefig(FIG_DIR / "gru_variants_p28_val_curves.png", dpi=150, bbox_inches="tight")
plt.show()
print("saved", FIG_DIR / "gru_variants_p28_val_curves.png")"""
    ),
    md("## Parameter counts"),
    code(
        """@torch.no_grad()
def count_trainable_deduped(model: nn.Module) -> int:
    seen: set[int] = set()
    n = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        n += int(p.numel())
    return n


def frozen_recurrent_storage(cell: CorticallyGatedResidualGRUCell) -> dict[str, int]:
    if getattr(cell, "share_recurrent_stack_across_gates", False):
        stacks = [cell.gates_shared]
    else:
        stacks = [cell.gates_r, cell.gates_z, cell.gates_h]
    return {
        "n_physical_stacks": len(stacks),
        "W_bio_elements": sum(int(s.W_bio.numel()) for s in stacks),
        "M_dense_elements": sum(int(s.M_dense.numel()) for s in stacks),
        "Sigma_dense_elements": sum(int(s.Sigma_dense.numel()) for s in stacks),
    }


models: dict[str, nn.Module] = {}
param_rows = []
for label in RUNS:
    model, cfg, meta, d = load_best_model(label)
    models[label] = model
    led = ledger_cortical(model)
    b = led.breakdown
    fr = frozen_recurrent_storage(model.cell)
    param_rows.append(
        {
            "label": label,
            "trainable_count": count_trainable_deduped(model),
            "gradient_active_N_grad": led.gradient_active,
            "plasticity_active": b["plasticity_gradient_active"],
            "gate_biases": b["gate_biases"],
            "thalamic_active": b["thalamic_active"],
            "readout": b["readout"],
            "M_dense_nnz_per_gate": b["M_dense_nnz_per_gate"],
            **fr,
        }
    )
param_df = pd.DataFrame(param_rows)
display(param_df)"""
    ),
    code(
        """print("Trainable parameters by module (baseline):")
display(summarize_trainable_by_module(models["baseline"]))

print("Trainable tensors in shared variant (single physical delta_theta):")
display(
    trainable_parameter_dataframe(models["shared_weff"]).query(
        "name.str.contains('delta_theta|gates_', regex=True)"
    )
)"""
    ),
    md(
        """### Gradient mask sanity check

After one backward step, gradients on `delta_theta` must be **zero** on mask-dead entries and non-zero on allowed plastic edges."""
    ),
    code(
        """from nn_model_biological.common.data import load_pmnist_cache, make_loaders

_, cfg, _, _ = load_best_model("baseline")
cache = load_pmnist_cache(cfg.cache_path, map_location="cpu")
train_loader, _, _ = make_loaders(cache, batch_size=16, device=torch.device("cpu"))
model = models["baseline"]
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
u, y = next(iter(train_loader))
opt.zero_grad(set_to_none=True)
loss = nn.CrossEntropyLoss()(model(u), y)
loss.backward()
rows = []
for gate in ("r", "z", "h"):
    stack: DenseGateStack = getattr(model.cell, f"gates_{gate}")
    g = stack.delta_theta.grad
    m_pos = stack.M_dense > 0.5
    rows.append(
        {
            "gate": gate,
            "grad_on_dead": float(g[~m_pos].abs().sum().item()) if g is not None else float("nan"),
            "grad_on_live": float(g[m_pos].abs().sum().item()) if g is not None else float("nan"),
        }
    )
display(pd.DataFrame(rows))"""
    ),
    md("## Weight decomposition vs frozen $W_{\\mathrm{bio}}$"),
    code(
        """@torch.no_grad()
def plastic_increment(stack: DenseGateStack) -> torch.Tensor:
    plastic = stack.lambda_ * F.softplus(stack.delta_theta)
    if stack.enforce_plastic_dale:
        plastic = plastic * stack.Sigma_dense
    return stack.M_dense * plastic


def fro_norm(x: torch.Tensor) -> float:
    return float(x.detach().float().norm().item())


def gate_decomposition(cell: CorticallyGatedResidualGRUCell, gate: str) -> dict[str, torch.Tensor]:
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


def reconfig_table(model, label: str) -> pd.DataFrame:
    cell = model.cell
    rows = []
    for gate in ("r", "z", "h"):
        d = gate_decomposition(cell, gate)
        w_bio_n = fro_norm(d["W_bio"])
        inc_n = fro_norm(d["incW"])
        rows.append(
            {
                "label": label,
                "gate": gate,
                "norm_W_bio": w_bio_n,
                "norm_incW": inc_n,
                "norm_diff_masked": fro_norm(d["diff_masked"]),
                "reconfig_pct": 100.0 * inc_n / max(w_bio_n, 1e-12),
                "norm_W_eff_minus_W_bio_full": fro_norm(d["W_eff"] - d["W_bio"]),
            }
        )
    return pd.DataFrame(rows)

reconfig_parts = [reconfig_table(models[l], l) for l in RUNS]
reconfig_df = pd.concat(reconfig_parts, ignore_index=True)
display(reconfig_df.pivot(index="label", columns="gate", values="reconfig_pct").round(2))
display(reconfig_df.groupby("label")[["norm_incW", "reconfig_pct"]].mean().round(4))"""
    ),
    code(
        """for label in RUNS:
    cell = models[label].cell
    d = gate_decomposition(cell, "r")
    fig = plot_weight_panels(
        d["W_bio"], d["incW"], d["W_eff"], gate="r", title=f"{label} — gate r"
    )
    out = FIG_DIR / f"gru_variant_{label}_gate_r_panels.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)"""
    ),
    md(
        """## Matrix comparison vs trained baseline and Dale compliance

For each gate we compare **four matrices**: frozen $W_{\\mathrm{bio}}$, plastic increment $\\mathrm{incW}$, effective $W_{\\mathrm{eff}}$, and masked difference $\\mathrm{diff\_masked}=(W_{\\mathrm{eff}}-W_{\\mathrm{bio}})\\odot M$.

**Percent change** (Frobenius, relative to baseline checkpoint at the same gate):
\\[
\\text{pct\\_change} = 100 \\times \\|M_{\\mathrm{run}} - M_{\\mathrm{baseline}}\\|_F / \\|M_{\\mathrm{baseline}}\\|_F .
\\]

**Dale audit** (per source bin, on active mask entries): count synapses whose sign disagrees with the expected Dale sign $\\sigma_s$ from $\\Sigma$. Frozen $W_{\\mathrm{bio}}$ should satisfy Dale in all runs. With **plastic Dale enforced**, $\\mathrm{incW}$ and $W_{\\mathrm{eff}}$ should also satisfy Dale; the no-Dale variant may show violations on $\\mathrm{incW}$ / $W_{\\mathrm{eff}}$ because plastic magnitudes are unsigned."""
    ),
    code(
        '''MATRIX_KEYS = ("W_bio", "incW", "W_eff", "diff_masked")


def pct_change_fro(t_run: torch.Tensor, t_ref: torch.Tensor) -> float:
    n_ref = fro_norm(t_ref)
    return 100.0 * fro_norm(t_run - t_ref) / max(n_ref, 1e-12)


def matrix_change_vs_baseline(label: str) -> pd.DataFrame:
    """Frobenius % change of each matrix vs baseline checkpoint (per gate)."""
    ref_cell = models["baseline"].cell
    run_cell = models[label].cell
    rows = []
    for gate in ("r", "z", "h"):
        d_ref = gate_decomposition(ref_cell, gate)
        d_run = gate_decomposition(run_cell, gate)
        for key in MATRIX_KEYS:
            t_ref, t_run = d_ref[key], d_run[key]
            rows.append(
                {
                    "label": label,
                    "gate": gate,
                    "matrix": key,
                    "norm_baseline": fro_norm(t_ref),
                    "norm_abs_delta": fro_norm(t_run - t_ref),
                    "pct_change_vs_baseline": pct_change_fro(t_run, t_ref),
                }
            )
    return pd.DataFrame(rows)


def dale_audit_summary(label: str, *, tol: float = 1e-6) -> tuple[pd.DataFrame, pd.DataFrame]:
    cell: CorticallyGatedResidualGRUCell = models[label].cell
    detail = audit_cell_dale_all_gates(cell, list(cell.src_labels), tol=tol)
    detail = detail.copy()
    detail["label"] = label
    detail["plastic_dale_enforced"] = bool(cell.gates_r.enforce_plastic_dale)
    detail["share_stack"] = bool(getattr(cell, "share_recurrent_stack_across_gates", False))
    for col in ("viol_W_bio", "viol_incW", "viol_W_eff"):
        detail[f"pct_{col}"] = np.where(
            detail["n_active"] > 0,
            100.0 * detail[col] / detail["n_active"],
            0.0,
        )
    agg = (
        detail.groupby(["label", "gate", "plastic_dale_enforced"], as_index=False)
        .agg(
            n_active=("n_active", "sum"),
            viol_W_bio=("viol_W_bio", "sum"),
            viol_incW=("viol_incW", "sum"),
            viol_W_eff=("viol_W_eff", "sum"),
        )
    )
    for col in ("viol_W_bio", "viol_incW", "viol_W_eff"):
        agg[f"pct_{col}"] = np.where(
            agg["n_active"] > 0, 100.0 * agg[col] / agg["n_active"], 0.0
        )
    agg["dale_ok_W_bio"] = agg["viol_W_bio"] == 0
    agg["dale_ok_incW"] = agg["viol_incW"] == 0
    agg["dale_ok_W_eff"] = agg["viol_W_eff"] == 0
    return detail, agg


matrix_parts = [matrix_change_vs_baseline(l) for l in RUNS]
matrix_df = pd.concat(matrix_parts, ignore_index=True)

dale_detail_parts = []
dale_agg_parts = []
for lab in RUNS:
    det, agg = dale_audit_summary(lab)
    dale_detail_parts.append(det)
    dale_agg_parts.append(agg)
dale_detail_df = pd.concat(dale_detail_parts, ignore_index=True)
dale_agg_df = pd.concat(dale_agg_parts, ignore_index=True)

display(matrix_df)'''
    ),
    code(
        """def print_matrix_and_dale_report(
    matrix_df: pd.DataFrame,
    dale_agg_df: pd.DataFrame,
) -> None:
    print("\\n" + "=" * 78)
    print("MATRIX % CHANGE VS BASELINE CHECKPOINT (Frobenius)")
    print("=" * 78)
    for label in RUNS:
        sub = matrix_df[matrix_df["label"] == label]
        print(f"\\n--- {label} ---")
        if label == "baseline":
            print("  (reference run — expect ~0% everywhere)")
        for gate in ("r", "z", "h"):
            print(f"  gate {gate}:")
            g = sub[sub["gate"] == gate]
            for _, row in g.iterrows():
                print(
                    f"    {row['matrix']:12s}  "
                    f"pct_change={row['pct_change_vs_baseline']:8.4f}%  "
                    f"||delta||_F={row['norm_abs_delta']:.4f}"
                )
        means = sub.groupby("matrix")["pct_change_vs_baseline"].mean()
        print("  mean pct_change over gates:")
        for k, v in means.items():
            print(f"    {k:12s}  {v:8.4f}%")

    print("\\n" + "=" * 78)
    print("DALE SIGN COMPLIANCE (active masked edges)")
    print("=" * 78)
    for label in RUNS:
        sub = dale_agg_df[dale_agg_df["label"] == label]
        enforced = bool(sub["plastic_dale_enforced"].iloc[0]) if len(sub) else None
        print(f"\\n--- {label} ---  plastic_dale_enforced={enforced}")
        for _, row in sub.iterrows():
            print(
                f"  gate {row['gate']}: "
                f"W_bio viol={int(row['viol_W_bio'])} ({row['pct_viol_W_bio']:.4f}%), "
                f"incW viol={int(row['viol_incW'])} ({row['pct_viol_incW']:.4f}%), "
                f"W_eff viol={int(row['viol_W_eff'])} ({row['pct_viol_W_eff']:.4f}%)  "
                f"ok=({row['dale_ok_W_bio']},{row['dale_ok_incW']},{row['dale_ok_W_eff']})"
            )
        ok_all = (
            sub["dale_ok_W_bio"].all()
            and sub["dale_ok_incW"].all()
            and sub["dale_ok_W_eff"].all()
        )
        print(f"  all gates Dale-clean: {bool(ok_all)}")


print_matrix_and_dale_report(matrix_df, dale_agg_df)

print("\\nPivot: pct_change W_eff vs baseline (%)")
display(
    matrix_df[matrix_df["matrix"] == "W_eff"]
    .pivot(index="label", columns="gate", values="pct_change_vs_baseline")
    .round(4)
)
print("\\nPivot: pct_change incW vs baseline (%)")
display(
    matrix_df[matrix_df["matrix"] == "incW"]
    .pivot(index="label", columns="gate", values="pct_change_vs_baseline")
    .round(4)
)
print("\\nPivot: pct_change W_bio vs baseline (%) — expect ~0 (frozen prior)")
display(
    matrix_df[matrix_df["matrix"] == "W_bio"]
    .pivot(index="label", columns="gate", values="pct_change_vs_baseline")
    .round(6)
)
display(dale_agg_df)"""
    ),
    code(
        """# Optional: gate-level heatmap of |W_eff_run - W_eff_baseline| for non-baseline runs
for label in ("no_dale_plastic", "shared_weff"):
    cell = models[label].cell
    ref = models["baseline"].cell
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, gate in zip(axes, ("r", "z", "h")):
        d_run = gate_decomposition(cell, gate)
        d_ref = gate_decomposition(ref, gate)
        diff = (d_run["W_eff"] - d_ref["W_eff"]).detach().abs().cpu().numpy()
        im = ax.imshow(diff, aspect="equal", cmap="magma")
        ax.set_title(f"{label} |ΔW_eff| gate {gate}")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Absolute W_eff change vs baseline ({label})")
    fig.tight_layout()
    out = FIG_DIR / f"gru_variant_{label}_delta_Weff_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    print("saved", out)

# delta_theta: baseline vs no_dale only (same triple-stack layout)
rows = []
for gate in ("r", "z", "h"):
    s0 = getattr(models["baseline"].cell, f"gates_{gate}")
    s1 = getattr(models["no_dale_plastic"].cell, f"gates_{gate}")
    n0 = fro_norm(s0.delta_theta)
    rows.append(
        {
            "gate": gate,
            "norm_delta_theta": fro_norm(s1.delta_theta - s0.delta_theta),
            "pct_change_delta_theta": 100.0 * fro_norm(s1.delta_theta - s0.delta_theta) / max(n0, 1e-12),
        }
    )
print("\\ndelta_theta vs baseline (no_dale variant only):")
display(pd.DataFrame(rows))"""
    ),
    md(
        """### Reading the matrix / Dale tables

- **$W_{\\mathrm{bio}}$ pct_change** should be $\\approx 0\\%$ for all variants: the connectome prior is frozen and identical across runs.
- **$W_{\\mathrm{eff}}$ pct_change** measures how much the *trained* recurrent map moved relative to baseline; shared-stack and no-Dale runs can differ strongly in $\\mathrm{incW}$ while validation stays similar.
- **Dale on $W_{\\mathrm{bio}}$** should hold everywhere. **Dale on $\\mathrm{incW}$ / $W_{\\mathrm{eff}}$** should hold when `enforce_plastic_dale=True`; the no-Dale ablation is expected to break plastic/effective sign consistency."""
    ),
    md(
        """## Interpretation

- **No plastic Dale:** trainable count matches the triple-stack baseline; $N_{\\mathrm{grad}}$ matches because mask routing is unchanged. Dale violations on $\\mathrm{incW}$/$W_{\\mathrm{eff}}$ confirm plastic sign constraints were removed; matrix % tables show how much $W_{\\mathrm{eff}}$ still differs from baseline.
- **Shared stack:** far fewer **trainable** parameters (one $\\Delta\\Theta$ instead of three) with the same $N_{\\mathrm{grad}}$; per-gate $W_{\\mathrm{eff}}$ pct_change vs baseline quantifies how parameter sharing changes the fitted map.
- **Reconfiguration index** $\\|{\\mathrm{incW}}\\|_F / \\|W_{\\mathrm{bio}}\\|_F$ is measured vs the frozen prior; **pct_change** columns measure drift vs the **trained baseline** checkpoint."""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {OUT}")
