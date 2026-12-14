#!/usr/bin/env python3
"""Forward-pass gate statistics for baseline vs train-noise bio GRU checkpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import temporal_compare_helpers as tch  # noqa: E402
from nn_model.run_layout import resolve_run_dir  # noqa: E402
from nn_model_biological.common.data import load_pmnist_cache, make_loaders  # noqa: E402
from thesis_suite_figures import MEMORIA_FIGURES  # noqa: E402

OUT_DIR = ROOT / "docs" / "generated" / "chapter9"
ARTIFACTS = ROOT.parent / "cortical_v2_prep" / "artifacts" / "H512_within_fixedk_pure"

COMPARE_RUNS = {
    "baseline": "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
    "trainaug_noise": "gru_bio_H512_p28_trainaug_noise020",
}


@torch.no_grad()
def collect_gate_stats(
    run_id: str,
    *,
    cache_path: Path,
    device: str = "cpu",
    max_batches: int = 32,
) -> pd.DataFrame:
    run_dir = resolve_run_dir(run_id, root=ROOT)
    if run_dir is None:
        raise FileNotFoundError(run_id)
    model, dev = tch.load_bio_model(run_dir, cache_path=cache_path, device=device)
    cache = load_pmnist_cache(cache_path, map_location="cpu")
    _, val_loader, _ = make_loaders(cache, batch_size=128, device=dev, seed=0)

    rows: list[dict] = []
    for bi, (u, _y) in enumerate(val_loader):
        if bi >= max_batches:
            break
        u = u.to(dev)
        drives = model.thalamus(u)
        _b, t_len, _ = drives.shape
        h = model.initial_state(u.shape[0], device=dev, dtype=u.dtype)
        for t in range(t_len):
            h, aux = model.cell(h, drives[:, t, :], return_aux=True)
            r, z = aux["r"], aux["z"]
            rows.append(
                {
                    "run_id": run_id,
                    "timestep": t + 1,
                    "r_mean": float(r.mean()),
                    "r_std": float(r.std()),
                    "z_mean": float(z.mean()),
                    "z_std": float(z.std()),
                    "r_sat_low_frac": float((r < 0.05).float().mean()),
                    "r_sat_high_frac": float((r > 0.95).float().mean()),
                    "z_sat_low_frac": float((z < 0.05).float().mean()),
                    "z_sat_high_frac": float((z > 0.95).float().mean()),
                    "h_abs_mean": float(h.abs().mean()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = ARTIFACTS / "pmnist_cache_p28.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Gate analysis device: {device}")

    frames: list[pd.DataFrame] = []
    for condition, run_id in COMPARE_RUNS.items():
        df = collect_gate_stats(run_id, cache_path=cache, device=device)
        df["condition"] = condition
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    full.to_csv(OUT_DIR / "gate_stats_trainaug.csv", index=False)

    agg = full.groupby(["condition", "timestep"], as_index=False).mean(numeric_only=True)
    agg.to_csv(OUT_DIR / "gate_stats_trainaug_summary.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    metrics = [
        ("r_mean", "Reset gate $r_t$ mean"),
        ("z_mean", "Update gate $z_t$ mean"),
        ("r_sat_high_frac", "Fraction $r_t > 0.95$"),
        ("z_sat_low_frac", "Fraction $z_t < 0.05$"),
    ]
    colors = {"baseline": "#1565C0", "trainaug_noise": "#C62828"}
    for ax, (col, title) in zip(axes.flat, metrics, strict=False):
        for cond, grp in agg.groupby("condition"):
            ax.plot(
                grp["timestep"],
                grp[col],
                color=colors.get(cond, "gray"),
                linewidth=2,
                label=cond.replace("_", " "),
            )
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("Timestep $t$")
    axes[1, 1].set_xlabel("Timestep $t$")
    fig.suptitle("Gate statistics on clean validation (bio GRU checkpoints)", fontweight="bold")
    fig.tight_layout()
    out = MEMORIA_FIGURES / "trainaug_gate_stats_gru.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    print(f"Wrote {OUT_DIR / 'gate_stats_trainaug.csv'}")


if __name__ == "__main__":
    main()
