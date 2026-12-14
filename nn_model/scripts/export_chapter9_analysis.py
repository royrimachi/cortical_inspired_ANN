#!/usr/bin/env python3
"""Export Chapter 9 figures and CSV diagnostics from the H512 thesis suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import temporal_compare_helpers as tch  # noqa: E402
from export_results_synthesis_tables import FAIR_P14, FAIR_P28  # noqa: E402
from nn_model.run_layout import resolve_run_dir  # noqa: E402
from thesis_suite_figures import MEMORIA_FIGURES  # noqa: E402

ARTIFACTS = ROOT.parent / "cortical_v2_prep" / "artifacts" / "H512_within_fixedk_pure"
OUT_DIR = ROOT / "docs" / "generated" / "chapter9"

RUNS = {
    "bio_gru_p28": FAIR_P28["gru"]["bio"],
    "art_gru_p28": FAIR_P28["gru"]["art"],
    "bio_gru_p14": FAIR_P14["gru"]["bio"],
    "art_gru_p14": FAIR_P14["gru"]["art"],
    "bio_rnn_p28": FAIR_P28["rnn"]["bio"],
    "art_rnn_p28": FAIR_P28["rnn"]["art"],
    "bio_rnn_p14": FAIR_P14["rnn"]["bio"],
    "art_rnn_p14": FAIR_P14["rnn"]["art"],
    "bio_gru_noise": "gru_bio_H512_p28_trainaug_noise020",
}

STYLE = {
    "biological": {"color": "#1565C0", "ls": "-", "label": "Bio"},
    "artificial": {"color": "#E65100", "ls": "--", "label": "Standard"},
}


def _best_meta(run_id: str) -> dict:
    run_dir = resolve_run_dir(run_id, root=ROOT)
    if run_dir is None:
        raise FileNotFoundError(f"missing run dir: {run_id}")
    meta_path = run_dir / "best_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing best_meta.json: {run_id}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _plot_metrics_curves(
    run_specs: list[tuple[str, str, str]],
    out_path: Path,
    *,
    title: str,
    ylabel: str = "Validation accuracy",
) -> None:
    """Plot validation curves from metrics.csv. run_specs: (run_id, paradigm, display_label)."""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for run_id, paradigm, disp in run_specs:
        run_dir = resolve_run_dir(run_id, root=ROOT)
        if run_dir is None:
            continue
        df = pd.read_csv(run_dir / "metrics.csv")
        st = STYLE[paradigm]
        ax.plot(
            df["epoch"],
            df["val_acc"],
            color=st["color"],
            linestyle=st["ls"],
            linewidth=2,
            label=disp,
            alpha=0.9,
        )
        meta = _best_meta(run_id)
        ep, acc = int(meta["epoch"]), float(meta["val_acc"])
        ax.plot(
            ep, acc, marker="*", markersize=14, color=st["color"], markeredgecolor="k", zorder=5
        )
        ax.annotate(
            f"{acc:.4f} @ {ep}",
            (ep, acc),
            textcoords="offset points",
            xytext=(6, 8),
            fontsize=8,
            color=st["color"],
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(0.05, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def _temporal_row(run_id: str, *, label: str, family: str = "gru") -> dict:
    run_dir = resolve_run_dir(run_id, root=ROOT)
    if run_dir is None:
        raise FileNotFoundError(run_id)
    paradigm = "biological" if run_id.startswith(("gru_bio", "rnn_bio")) else "artificial"
    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "family": family,
        "paradigm": paradigm,
        "label": label,
        "lr_variant": "baseline",
        "lr": 0.001,
    }


def _plot_prefix_grid(df: pd.DataFrame, out_path: Path) -> None:
    panels = [
        ("Bio GRU", 28, "gru"),
        ("Bio GRU", 14, "gru"),
        ("Bio RNN", 28, "rnn"),
        ("Bio RNN", 14, "rnn"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for ax, (fam, p, family_key) in zip(axes.flat, panels, strict=False):
        sub = df[(df["p"] == p) & (df["family"] == family_key)]
        for label, grp in sub.groupby("label"):
            paradigm = grp["paradigm"].iloc[0]
            st = STYLE[paradigm]
            ax.plot(
                grp["timestep"],
                grp["prefix_acc"],
                color=st["color"],
                linestyle=st["ls"],
                linewidth=2,
                marker="o",
                markersize=3,
                label=label.replace("$", "").replace("{=}", "="),
            )
        ax.set_xlabel("Timestep $t$")
        ax.set_title(f"{fam}, $p={p}$, $T={784 // p}$", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.0, 1.0)
        ax.legend(loc="lower right", fontsize=8)
    axes[0, 0].set_ylabel("Prefix validation accuracy")
    axes[1, 0].set_ylabel("Prefix validation accuracy")
    fig.suptitle("Prefix accuracy: Bio vs standard matched pairs", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def export_prefix_analysis(*, device: str = "cpu", max_batches: int = 40) -> pd.DataFrame:
    specs = [
        ("bio_gru_p28", "Bio GRU $p{=}28$", 28, "gru"),
        ("art_gru_p28", "Std GRU $p{=}28$", 28, "gru"),
        ("bio_gru_p14", "Bio GRU $p{=}14$", 14, "gru"),
        ("art_gru_p14", "Std GRU $p{=}14$", 14, "gru"),
        ("bio_rnn_p28", "Bio RNN $p{=}28$", 28, "rnn"),
        ("art_rnn_p28", "Std RNN $p{=}28$", 28, "rnn"),
        ("bio_rnn_p14", "Bio RNN $p{=}14$", 14, "rnn"),
        ("art_rnn_p14", "Std RNN $p{=}14$", 14, "rnn"),
    ]
    records: list[dict] = []
    for key, label, p, family in specs:
        run_id = RUNS[key]
        cache = ARTIFACTS / f"pmnist_cache_p{p}.pt"
        row = _temporal_row(run_id, label=label, family=family)
        cr = tch.eval_temporal_curve(
            row,
            cache_path=cache,
            split="val",
            batch_size=128,
            max_batches=max_batches,
            device=device,
        )
        for t, acc in zip(cr.timesteps, cr.prefix_acc, strict=False):
            records.append(
                {
                    "run_id": run_id,
                    "label": label,
                    "family": family,
                    "paradigm": row["paradigm"],
                    "p": p,
                    "timestep": t,
                    "prefix_acc": acc,
                }
            )
    df = pd.DataFrame(records)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "prefix_curves.csv", index=False)

    summary_rows = []
    for (run_id, p), grp in df.groupby(["run_id", "p"]):
        final_t = int(grp["timestep"].max())
        final_acc = float(grp.loc[grp["timestep"] == final_t, "prefix_acc"].iloc[0])
        mid_t = final_t // 2
        mid_acc = float(grp.loc[grp["timestep"] == mid_t, "prefix_acc"].iloc[0])
        summary_rows.append(
            {
                "run_id": run_id,
                "p": p,
                "T": final_t,
                "prefix_acc_mid": mid_acc,
                "prefix_acc_final": final_acc,
                "prefix_delta": final_acc - float(grp["prefix_acc"].iloc[0]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "prefix_summary.csv", index=False)

    _plot_prefix_grid(df, MEMORIA_FIGURES / "fair_pair_prefix_grid.png")
    return summary


def export_latex_number_block() -> str:
    lines = ["% Auto-generated number block for Chapter 9 copy-check"]
    for key, run_id in RUNS.items():
        m = _best_meta(run_id)
        lines.append(f"% {key}: {m['val_acc']:.4f} @ epoch {m['epoch']}")
    return "\n".join(lines)


def main() -> None:
    MEMORIA_FIGURES.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    _plot_metrics_curves(
        [
            (RUNS["bio_gru_p28"], "biological", "Bio GRU"),
            (RUNS["art_gru_p28"], "artificial", "Standard GRU ($N_{\\mathrm{grad}}$-matched)"),
        ],
        MEMORIA_FIGURES / "fair_pair_gru_p28_curves.png",
        title="Canonical fair pair: Bio GRU vs standard GRU at $p=28$, $T=28$",
    )

    _plot_metrics_curves(
        [
            (RUNS["bio_gru_p28"], "biological", "Bio GRU"),
            (RUNS["bio_rnn_p28"], "biological", "Bio RNN"),
        ],
        MEMORIA_FIGURES / "bio_baseline_curves_p28.png",
        title="Bio baselines on clean permuted MNIST ($p=28$)",
    )

    _plot_metrics_curves(
        [
            (RUNS["bio_gru_p28"], "biological", "Bio GRU baseline"),
            (RUNS["bio_gru_noise"], "biological", "Bio GRU train-noise ($\\sigma=0.2$)"),
        ],
        MEMORIA_FIGURES / "trainaug_noise_gru_curves.png",
        title="Train-time Gaussian noise: Bio GRU ($p=28$, clean validation)",
    )

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    print(f"Prefix analysis device: {device}")
    export_prefix_analysis(device=device)

    block = export_latex_number_block()
    (OUT_DIR / "latex_numbers.txt").write_text(block + "\n", encoding="utf-8")
    print(block)
    print(f"\nWrote diagnostics under {OUT_DIR}")


if __name__ == "__main__":
    main()
