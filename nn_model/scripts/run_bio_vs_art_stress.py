#!/usr/bin/env python3
"""Prefix temporal stress tests (S1–S4) on four representative bio vs art runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import temporal_compare_helpers as tch  # noqa: E402

CACHE_PATH = ROOT.parent / "cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt"
OUT_DIR = ROOT / "runs/bio_vs_art_temporal"
STRESS_DIR = OUT_DIR / "stress"
PIXELS_PER_STEP = 28  # H512 p28: 16*16/28 per step — verify from cache

REPRESENTATIVE = [
    {
        "run_id": "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
        "run_dir": ROOT
        / "runs/biological/gru/H512_p28_fixedk_pure_builtin_lr_axis"
        / "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
        "family": "gru",
        "paradigm": "biological",
        "lr_variant": "baseline",
        "lr": 0.001,
    },
    {
        "run_id": "rnn_bio_full_H512_p28_fixedk_pure_builtin_lr_down",
        "run_dir": ROOT
        / "runs/biological/rnnfull/H512_p28_fixedk_pure_builtin_lr_axis"
        / "rnn_bio_full_H512_p28_fixedk_pure_builtin_lr_down",
        "family": "rnn",
        "paradigm": "biological",
        "lr_variant": "down",
        "lr": 0.0025,
    },
    {
        "run_id": "art_gru_H512_p28_C_full",
        "run_dir": ROOT / "runs/artificial/gru/C/H512_p28_fixedk_pure_full/art_gru_H512_p28_C_full",
        "family": "gru",
        "paradigm": "artificial",
    },
    {
        "run_id": "art_rnn_H512_p28_C_full",
        "run_dir": ROOT / "runs/artificial/rnn/C/H512_p28_fixedk_pure_full/art_rnn_H512_p28_C_full",
        "family": "rnn",
        "paradigm": "artificial",
    },
]


def _infer_pixels_per_step() -> int:
    from nn_model_biological.common.data import load_pmnist_cache

    cache = load_pmnist_cache(CACHE_PATH, map_location="cpu")
    return int(cache.pixels_per_step)


def run_prefix_stress(
    rows: list[dict],
    *,
    condition: str,
    levels: list[float],
    max_batches: int | None,
    device: str,
    pixels_per_step: int,
) -> pd.DataFrame:
    records: list[dict] = []
    for level in levels:
        for row in rows:
            if condition == "noise":

                def transform(u, s=level):
                    return tch.apply_gaussian_noise(u, s)

                cond_key = f"sigma={level}"
            else:

                def transform(u, f=level, ps=pixels_per_step):
                    return tch.apply_chunk_dropout(u, f, pixels_per_step=ps)

                cond_key = f"dropout_frac={level}"
            res = tch.eval_prefix_at_timesteps(
                row,
                timesteps=tch.STRESS_PREFIX_TIMESTEPS,
                cache_path=CACHE_PATH,
                max_batches=max_batches,
                device=device,
                transform=transform if level > 0 else None,
            )
            for t, acc in zip(res["timesteps"], res["prefix_acc"], strict=False):
                records.append(
                    {
                        "condition": condition,
                        "level": level,
                        "level_label": cond_key,
                        "run_id": res["run_id"],
                        "label": res["label"],
                        "family": res["family"],
                        "paradigm": res["paradigm"],
                        "timestep": t,
                        "prefix_acc": acc,
                        "n_val": res["n_val"],
                    }
                )
            print(
                f"  {condition} {cond_key} {row['run_id']} t14={res['prefix_acc'][0]:.4f} t28={res['prefix_acc'][1]:.4f}"
            )
    return pd.DataFrame(records)


def run_geometry_sparsity(
    rows: list[dict],
    *,
    sample_indices: np.ndarray,
    device: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pca_rows: list[dict] = []
    sp_rows: list[dict] = []
    for row in rows:
        print("geometry", row["run_id"])
        res = tch.eval_hidden_geometry_and_sparsity(
            row,
            sample_indices=sample_indices,
            cache_path=CACHE_PATH,
            device=device,
        )
        for pr in res["pca"]:
            pca_rows.append(
                {**{k: res[k] for k in ("run_id", "label", "family", "paradigm")}, **pr}
            )
        for t, sp in res["sparsity"].items():
            sp_rows.append(
                {
                    "run_id": res["run_id"],
                    "label": res["label"],
                    "family": res["family"],
                    "paradigm": res["paradigm"],
                    "timestep": t,
                    "hidden_dim": res["hidden_dim"],
                    **sp,
                }
            )
    return pd.DataFrame(pca_rows), pd.DataFrame(sp_rows)


def _plot_stress_curves(
    noise_df: pd.DataFrame, drop_df: pd.DataFrame, pca_df: pd.DataFrame
) -> None:
    for cond_name, df in ("noise", noise_df), ("dropout", drop_df):
        if df.empty:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, (family, paradigm) in zip(
            axes.ravel(),
            [
                ("gru", "biological"),
                ("gru", "artificial"),
                ("rnn", "biological"),
                ("rnn", "artificial"),
            ],
            strict=False,
        ):
            sub = df[(df["family"] == family) & (df["paradigm"] == paradigm)]
            if sub.empty:
                ax.set_visible(False)
                continue
            for t in tch.STRESS_PREFIX_TIMESTEPS:
                st = sub[sub["timestep"] == t].sort_values("level")
                if not st.empty:
                    ax.plot(st["level"], st["prefix_acc"], marker="o", label=f"t={t}")
            ax.set_title(f"{family} {paradigm}")
            ax.set_xlabel(cond_name)
            ax.set_ylabel("prefix acc")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(STRESS_DIR / f"prefix_{cond_name}_curves.png", dpi=150)
        plt.close(fig)

    if not pca_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, family in zip(axes, ("gru", "rnn"), strict=False):
            sub = pca_df[pca_df["family"] == family]
            for label, g in sub.groupby("label"):
                ax.plot(g["timestep"], g["silhouette_pca2"], marker="o", label=label)
            ax.set_title(f"{family} — PCA silhouette")
            ax.set_xlabel("t")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(STRESS_DIR / "pca_silhouette.png", dpi=150)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--pca-samples", type=int, default=100)
    ap.add_argument("--only-geometry", action="store_true", help="Skip S1/S2 if CSVs exist")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    STRESS_DIR.mkdir(parents=True, exist_ok=True)

    art_rows = tch.build_art_run_rows([r for r in REPRESENTATIVE if r["paradigm"] == "artificial"])
    bio_rows = [r for r in REPRESENTATIVE if r["paradigm"] == "biological"]
    rows = bio_rows + art_rows
    pixels_per_step = _infer_pixels_per_step()

    noise_path = STRESS_DIR / "prefix_noise.csv"
    drop_path = STRESS_DIR / "prefix_dropout.csv"
    if args.only_geometry and noise_path.is_file() and drop_path.is_file():
        noise_df = pd.read_csv(noise_path)
        drop_df = pd.read_csv(drop_path)
        print("Skipping S1/S2 (existing CSVs)")
    else:
        print("S1 noise")
        noise_df = run_prefix_stress(
            rows,
            condition="noise",
            levels=list(tch.STRESS_NOISE_SIGMAS),
            max_batches=args.max_batches,
            device=device,
            pixels_per_step=pixels_per_step,
        )
        noise_df.to_csv(noise_path, index=False)

        print("S2 dropout")
        drop_df = run_prefix_stress(
            rows,
            condition="dropout",
            levels=list(tch.STRESS_DROPOUT_FRACS),
            max_batches=args.max_batches,
            device=device,
            pixels_per_step=pixels_per_step,
        )
        drop_df.to_csv(drop_path, index=False)

    print("S3/S4 geometry — collect labels from bio baseline")
    ref_row = bio_rows[0]
    ref_diag = tch.eval_prefix_diagnostics(
        ref_row,
        cache_path=CACHE_PATH,
        max_batches=args.max_batches,
        device=device,
        store_per_sample=True,
    )
    sample_idx = tch.select_stratified_indices(
        ref_diag.per_sample_labels, n_samples=args.pca_samples, seed=42
    )
    pca_df, sp_df = run_geometry_sparsity(rows, sample_indices=sample_idx, device=device)
    pca_df.to_csv(STRESS_DIR / "pca_silhouette.csv", index=False)
    sp_df.to_csv(STRESS_DIR / "sparsity.csv", index=False)

    _plot_stress_curves(noise_df, drop_df, pca_df)
    meta = {
        "max_batches": args.max_batches,
        "device": device,
        "pca_samples": args.pca_samples,
        "pixels_per_step": pixels_per_step,
        "run_ids": [r["run_id"] for r in rows],
    }
    (STRESS_DIR / "stress_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote stress outputs to {STRESS_DIR}")


if __name__ == "__main__":
    main()
