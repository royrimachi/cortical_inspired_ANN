#!/usr/bin/env python3
"""Temporal prefix/step accuracy for H512 builtin LR-axis runs."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model_biological.common.checkpoint import extract_model_state_dict, load_checkpoint_file
from nn_model_biological.common.data import load_pmnist_cache, make_loaders
from nn_model_biological.common.eval import load_run_config
from nn_model_biological.common.task_model import PMNISTBioModel

LR_AXIS_ROOTS = [
    ROOT / "runs/biological/gru/H512_p28_fixedk_pure_builtin_lr_axis",
    ROOT / "runs/biological/rnnfull/H512_p28_fixedk_pure_builtin_lr_axis",
]
OUT_DIR = ROOT / "runs/lr_axis_temporal"
OUT_PREFIX_CSV = OUT_DIR / "prefix_accuracy.csv"
OUT_STEP_CSV = OUT_DIR / "step_accuracy.csv"
OUT_SUMMARY_CSV = OUT_DIR / "summary.csv"
OUT_PLOT_PREFIX = OUT_DIR / "prefix_accuracy_curves.png"
OUT_PLOT_STEP = OUT_DIR / "step_accuracy_curves.png"
OUT_PLOT_COMPARE = OUT_DIR / "prefix_by_cell_type.png"

PREP_ROOT = ROOT.parent / "cortical_v2_prep"
PATH_REMAPS = [
    ("/home/andreu-cuina/cortical_inspired_ANN/cortical_v2_prep", str(PREP_ROOT)),
    ("/home/andreu-cuina/cortical_inspired_ANN/nn_model", str(ROOT)),
]


def _remap_path(p: str | Path) -> Path:
    s = str(p)
    for old, new in PATH_REMAPS:
        if s.startswith(old):
            s = new + s[len(old) :]
    return Path(s).expanduser().resolve()


def _lr_variant(run_id: str) -> str:
    if run_id.endswith("_baseline"):
        return "baseline"
    m = re.search(r"_lr_(up|down)$", run_id)
    return m.group(1) if m else "unknown"


def discover_lr_axis_runs() -> list[dict]:
    rows: list[dict] = []
    for axis_root in LR_AXIS_ROOTS:
        if not axis_root.is_dir():
            continue
        for run_dir in sorted(axis_root.iterdir()):
            if not run_dir.is_dir():
                continue
            cfg_path = run_dir / "config.json"
            if not cfg_path.is_file() or not (run_dir / "best_model.pt").is_file():
                continue
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            run_id = str(cfg.get("run_id", run_dir.name))
            rows.append(
                {
                    "run_id": run_id,
                    "run_dir": str(run_dir.resolve()),
                    "cell_type": cfg.get(
                        "cell_type", cfg.get("cell", {}).get("cell_type", "unknown")
                    ),
                    "pixels_per_step": int(cfg.get("pixels_per_step", 0)),
                    "lr": float(cfg.get("lr", 0.0)),
                    "lr_variant": _lr_variant(run_id),
                    "training_finished": bool(cfg.get("finished_at") and cfg.get("stop_reason")),
                    "best_val_acc": cfg.get("best_val_acc"),
                    "epochs_completed": cfg.get("epochs_completed"),
                }
            )
    return rows


def load_model_for_lr_axis_run(
    run_row: dict,
    *,
    device: str = "cuda",
) -> tuple[PMNISTBioModel, object, torch.device, object, dict]:
    """Load best checkpoint with IO bins and cache paths taken from config.json."""
    run_dir = Path(run_row["run_dir"])
    cfg, raw = load_run_config(run_dir)

    readout_bins = tuple(raw.get("readout_bins", cfg.readout_bins))
    thalamic_targets = tuple(raw.get("thalamic_targets", cfg.thalamic_targets))
    cache_path = _remap_path(raw.get("cache_path", cfg.resolve_cache_path()))
    artifacts_dir = _remap_path(raw["cell"]["artifacts_dir"])

    cell = replace(cfg.cell, artifacts_dir=artifacts_dir)
    cfg = replace(
        cfg,
        cell=cell,
        cache_path=cache_path,
        readout_bins=readout_bins,
        thalamic_targets=thalamic_targets,
    )

    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    cache = load_pmnist_cache(cache_path, map_location="cpu")

    model = PMNISTBioModel.from_artifacts(artifacts_dir, cfg, device=dev)
    ckpt_path = run_dir / "best_model.pt"
    state = extract_model_state_dict(load_checkpoint_file(ckpt_path, weights_only=True))
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, cfg, dev, cache, raw


@dataclass
class CurveResult:
    run_id: str
    cell_type: str
    lr_variant: str
    lr: float
    p: int
    split: str
    timesteps: list[int]
    prefix_acc: list[float]
    step_acc: list[float]


@torch.no_grad()
def _roll_hidden_and_step_logits(model, x):
    drives = model.thalamus(x)
    _b, t_len, _ = drives.shape
    h = model.initial_state(_b, device=x.device, dtype=x.dtype)
    out = []
    for t in range(t_len):
        h = model.cell(h, drives[:, t, :])
        out.append(model.readout(h))
    return torch.stack(out, dim=1)


@torch.no_grad()
def _prefix_logits(model, x):
    _b, t_len, _d = x.shape
    out = []
    for t in range(t_len):
        out.append(model(x[:, : t + 1, :]))
    return torch.stack(out, dim=1)


@torch.no_grad()
def eval_temporal_for_run(
    run_row: dict,
    *,
    split: str = "val",
    batch_size: int = 128,
    max_batches: int | None = None,
    device: str = "cuda",
) -> CurveResult:
    model, _cfg, dev, cache, _meta = load_model_for_lr_axis_run(run_row, device=device)
    _tr, val_loader, test_loader = make_loaders(cache, batch_size=batch_size, device=dev, seed=0)
    loader = val_loader if split == "val" else test_loader

    t_len = cache.seq_len
    prefix_correct = torch.zeros(t_len, dtype=torch.long)
    step_correct = torch.zeros(t_len, dtype=torch.long)
    n_total = 0

    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u = u.to(dev)
        y = y.to(dev)

        step_logits = _roll_hidden_and_step_logits(model, u)
        pref_logits = _prefix_logits(model, u)
        step_pred = step_logits.argmax(dim=2)
        pref_pred = pref_logits.argmax(dim=2)

        y2 = y.view(-1, 1).expand(-1, t_len)
        step_correct += (step_pred == y2).sum(dim=0).cpu()
        prefix_correct += (pref_pred == y2).sum(dim=0).cpu()
        n_total += y.shape[0]

    if n_total == 0:
        raise RuntimeError(f"No samples evaluated: {run_row['run_id']}")

    return CurveResult(
        run_id=run_row["run_id"],
        cell_type=run_row["cell_type"],
        lr_variant=run_row["lr_variant"],
        lr=float(run_row["lr"]),
        p=int(run_row["pixels_per_step"]),
        split=split,
        timesteps=list(range(1, t_len + 1)),
        prefix_acc=(prefix_correct.float() / float(n_total)).tolist(),
        step_acc=(step_correct.float() / float(n_total)).tolist(),
    )


def _label(run_row: dict) -> str:
    short = "gru" if run_row["cell_type"] == "gru_bio" else "rnnfull"
    return f"{short} ({run_row['lr_variant']}, lr={run_row['lr']:g})"


def main() -> None:
    runs = discover_lr_axis_runs()
    if not runs:
        raise SystemExit("No LR-axis runs with best_model.pt found.")

    print(f"Found {len(runs)} LR-axis runs:")
    for r in runs:
        fin = "finished" if r["training_finished"] else "in_progress"
        print(f"  - {r['run_id']} [{fin}] lr={r['lr']} best_val={r.get('best_val_acc')}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    curve_results: list[CurveResult] = []
    failed: list[tuple[str, str, str]] = []

    for rr in runs:
        try:
            res = eval_temporal_for_run(rr, split="val", batch_size=128, device=device)
            curve_results.append(res)
            print(
                f"ok: {rr['run_id']} T={len(res.timesteps)} prefix_final={res.prefix_acc[-1]:.4f}"
            )
        except Exception as e:
            failed.append((rr["run_id"], type(e).__name__, str(e)))
            print(f"fail: {rr['run_id']} -> {type(e).__name__}: {e}")

    if not curve_results:
        raise SystemExit("No temporal curves computed.")

    run_by_id = {r["run_id"]: r for r in runs}
    prefix_rows: list[dict] = []
    step_rows: list[dict] = []
    summary_rows: list[dict] = []

    for cr in curve_results:
        meta = run_by_id[cr.run_id]
        for t, a in zip(cr.timesteps, cr.prefix_acc, strict=False):
            prefix_rows.append(
                {
                    "run_id": cr.run_id,
                    "label": _label(meta),
                    "cell_type": cr.cell_type,
                    "lr_variant": cr.lr_variant,
                    "lr": cr.lr,
                    "p": cr.p,
                    "split": cr.split,
                    "timestep": t,
                    "accuracy": float(a),
                }
            )
        for t, a in zip(cr.timesteps, cr.step_acc, strict=False):
            step_rows.append(
                {
                    "run_id": cr.run_id,
                    "label": _label(meta),
                    "cell_type": cr.cell_type,
                    "lr_variant": cr.lr_variant,
                    "lr": cr.lr,
                    "p": cr.p,
                    "split": cr.split,
                    "timestep": t,
                    "accuracy": float(a),
                }
            )
        mid = max(1, len(cr.timesteps) // 2)
        summary_rows.append(
            {
                "run_id": cr.run_id,
                "label": _label(meta),
                "cell_type": cr.cell_type,
                "lr_variant": cr.lr_variant,
                "lr": cr.lr,
                "training_finished": meta["training_finished"],
                "best_val_acc_training": meta.get("best_val_acc"),
                "split": cr.split,
                "T": len(cr.timesteps),
                "prefix_t1": cr.prefix_acc[0],
                "prefix_tmid": cr.prefix_acc[mid - 1],
                "prefix_tfinal": cr.prefix_acc[-1],
                "prefix_delta": cr.prefix_acc[-1] - cr.prefix_acc[0],
                "prefix_auc_mean": float(np.mean(cr.prefix_acc)),
                "step_t1": cr.step_acc[0],
                "step_tmid": cr.step_acc[mid - 1],
                "step_tfinal": cr.step_acc[-1],
                "step_delta": cr.step_acc[-1] - cr.step_acc[0],
                "step_auc_mean": float(np.mean(cr.step_acc)),
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prefix_df = pd.DataFrame(prefix_rows)
    step_df = pd.DataFrame(step_rows)
    summary_df = pd.DataFrame(summary_rows).sort_values(["cell_type", "lr"]).reset_index(drop=True)

    prefix_df.to_csv(OUT_PREFIX_CSV, index=False)
    step_df.to_csv(OUT_STEP_CSV, index=False)
    summary_df.to_csv(OUT_SUMMARY_CSV, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, df, title in [
        (axes[0], prefix_df, "Prefix online accuracy (val)"),
        (axes[1], step_df, "Per-step readout accuracy (val)"),
    ]:
        for label, g in df.groupby("label"):
            ax.plot(g["timestep"], g["accuracy"], marker="o", markersize=3, label=label)
        ax.set_title(title)
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Accuracy")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_PLOT_COMPARE, dpi=150)
    plt.close(fig)

    for df, path, title in [
        (prefix_df, OUT_PLOT_PREFIX, "Prefix accuracy"),
        (step_df, OUT_PLOT_STEP, "Per-step accuracy"),
    ]:
        plt.figure(figsize=(8, 5))
        for label, g in df.groupby("label"):
            plt.plot(g["timestep"], g["accuracy"], marker="o", markersize=3, label=label)
        plt.title(f"{title} — H512 LR axis (val)")
        plt.xlabel("Timestep")
        plt.ylabel("Accuracy")
        plt.grid(True, alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()

    print("\nSummary (temporal eval on best_model.pt):")
    print(summary_df.to_string(index=False))
    print(f"\nWrote {OUT_PREFIX_CSV}")
    print(f"Wrote {OUT_STEP_CSV}")
    print(f"Wrote {OUT_SUMMARY_CSV}")
    print(f"Wrote plots under {OUT_DIR}")
    if failed:
        print("\nFailed runs:")
        for rid, et, msg in failed:
            print(f"  {rid}: {et}: {msg}")


if __name__ == "__main__":
    main()
