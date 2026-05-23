#!/usr/bin/env python3
"""Export thesis figures: convergence curves and gate weight panels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from nn_model_biological.common.eval import load_model_from_run, load_run_config
from nn_model_biological.common.viz import gate_weight_decomposition, plot_gate_biases, plot_weight_panels

MEMORIA_FIGURES = _ROOT.parent.parent / "memoria" / "figures"
P16_GRID = _ROOT / "runs" / "v2_grid_thesis_p16"
P16_FALLBACK = _ROOT / "runs" / "v2_grid_thesis_overnight" / "EXP_20260520_003345_p16_lr0.003_poollast"


def _pick_p16_run() -> Path:
    if P16_GRID.is_dir():
        candidates = sorted(P16_GRID.glob("EXP_*_P16_C_*"))
        if candidates:
            return candidates[-1]
        for tag in ("P16_C", "P16_Base", "P16_Mem"):
            found = sorted(P16_GRID.glob(f"EXP_*_{tag}_*"))
            if found:
                return found[-1]
    return P16_FALLBACK


def _load_run_metrics(run_dir: Path) -> tuple[str, pd.DataFrame]:
    meta_path = run_dir / "best_meta.json"
    label = run_dir.name
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        label = f"{label} (best {meta.get('val_acc', 0):.1%} @ ep {meta.get('epoch', '?')})"
    return label, pd.read_csv(run_dir / "metrics.csv")


def export_convergence(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dirs: list[Path] = []
    if P16_GRID.is_dir():
        run_dirs = sorted(P16_GRID.glob("EXP_*"))
    if not run_dirs and P16_FALLBACK.is_dir():
        run_dirs = [P16_FALLBACK]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for run_dir in run_dirs:
        mpath = run_dir / "metrics.csv"
        if not mpath.is_file():
            continue
        label, df = _load_run_metrics(run_dir)
        short = run_dir.name.split("_P16_")[-1].split("_p16_")[0] if "_P16_" in run_dir.name else label[:24]
        ax1.plot(df["epoch"], df["val_acc"], label=short)
        ax2.plot(df["epoch"], df["val_loss"], label=short)

    ax1.set_xlabel("epoch")
    ax1.set_ylabel("val accuracy")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("val loss")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    fig.suptitle("p=16 thesis grid (partial runs)", fontsize=11)
    fig.tight_layout()
    out = out_dir / "convergence_curves_p16.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def export_weight_panels(run_dir: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "best_model.pt"
    if not ckpt.is_file():
        print(f"WARNING: no {ckpt}; skipping trained weight panels")
        return []

    model, cfg, _dev, _cache, _perm, _meta = load_model_from_run(run_dir, device="cpu")
    cell = model.cell
    prep_src = _ROOT.parent / "cortical_v2_prep" / "src"
    if str(prep_src) not in sys.path:
        sys.path.insert(0, str(prep_src))
    from cortical_v2_prep.viz import load_prep_artifacts

    data = load_prep_artifacts(cfg.cell.artifacts_dir)
    src_labels = data["src_labels"]
    saved: list[Path] = []
    for gate in ("r", "z", "h"):
        parts = gate_weight_decomposition(cell, gate)
        fig = plot_weight_panels(
            parts["W_bio"],
            parts["incW"],
            parts["W_eff"],
            gate=gate,
            title=f"{run_dir.name} gate {gate}",
        )
        out = out_dir / f"thesis_weight_gate_{gate}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")
        saved.append(out)

    fig_b = plot_gate_biases(cell, src_labels, title=run_dir.name)
    out_b = out_dir / "thesis_gate_biases.png"
    fig_b.savefig(out_b, dpi=200, bbox_inches="tight")
    plt.close(fig_b)
    print(f"Saved {out_b}")
    saved.append(out_b)
    return saved


def main() -> None:
    MEMORIA_FIGURES.mkdir(parents=True, exist_ok=True)
    export_convergence(MEMORIA_FIGURES)
    run_dir = _pick_p16_run()
    print(f"Weight export run: {run_dir}")
    export_weight_panels(run_dir, MEMORIA_FIGURES)


if __name__ == "__main__":
    main()
