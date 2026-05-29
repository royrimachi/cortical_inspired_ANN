#!/usr/bin/env python3
"""Build master_manifest.json for final H512 suite (p28 axes + p14 baseline)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_layout import (  # noqa: E402
    FINAL_RUN_IDS,
    P28_AXES,
    artifacts_dir,
    bio_run_dir,
    art_run_dir,
    art_target_b_from_run_id,
    axis_from_run_id,
    bio_family_from_run_id,
    art_family_from_run_id,
    cache_path,
    canonical_run_dir,
    pixels_from_run_id,
)

OUT = Path(__file__).resolve().parent / "master_manifest.json"
SRC = ROOT / "grids" / "final_h512_run_manifest.json"
P14_ART = ROOT / "grids" / "final_h512_art_pc1_p14_manifest.json"
P14_BIO_GRU = ROOT / "grids" / "p14_baseline_split" / "pc1_manifest.json"
P14_BIO_RNN = ROOT / "grids" / "p14_baseline_split" / "pc2_manifest.json"

ART_DEFAULTS = {
    "match_target": "gradient_active_B",
    "weight_decay": 0.01,
    "batch_size": 64,
    "epochs": 200,
    "early_stop_patience": 10,
    "early_stop_min_epochs": 25,
    "early_stop_min_delta": 0.001,
    "seed": 0,
    "checkpoint_every": 25,
    "device": "cuda",
}

BIO_DEFAULTS = {
    "H_tag": "H512",
    "weight_decay": 0.01,
    "batch_size": 64,
    "epochs": 200,
    "early_stop_patience": 10,
    "early_stop_min_epochs": 25,
    "early_stop_min_delta": 0.001,
    "safety_min_epochs": 25,
    "safety_memorization_train_acc": 0.98,
    "safety_memorization_gap": 0.12,
    "safety_val_collapse_acc": 0.12,
    "safety_val_collapse_after_epoch": 10,
    "seed": 0,
    "checkpoint_every": 50,
    "save_last_each_epoch": True,
    "allow_hparam_override": False,
    "log_every_batches": 50,
    "max_train_batches": None,
    "max_val_batches": None,
    "device": "cuda",
    "lambda_r": 1.0,
    "lambda_z": 1.0,
    "lambda_h": 1.0,
    "lambda_rec": 1.0,
    "readout_tail_steps": 5,
    "input_bins": ["L4_PC", "L6_PC"],
}


def _art_row(src: dict) -> dict:
    run_id = str(src["run_id"])
    p = int(src["pixels_per_step"])
    family = art_family_from_run_id(run_id)
    tb = int(src["reference_target_B"])
    row = {
        "phase": "ART",
        "run_id": run_id,
        "model_type": str(src["model_type"]),
        "model_family": family,
        "pixels_per_step": p,
        "input_dim": int(src.get("input_dim", p)),
        "p": p,
        "axis_change": None,
        "reference_target_B": tb,
        "hidden_size": int(src["hidden_size"]),
        "solved_trainable": int(src.get("solved_trainable", 0)),
        "abs_delta_vs_B": int(src.get("abs_delta_vs_B", 0)),
        "linked_bio_run_ids": list(src.get("linked_bio_run_ids", [])),
        "output_dir": str(art_run_dir(family, p, tb, run_id, root=ROOT)),
        "cache_path": str(cache_path(p, root=ROOT)),
        "artifacts_dir": str(artifacts_dir(root=ROOT)),
        **ART_DEFAULTS,
    }
    row.update({k: src[k] for k in ("lr", "grad_clip_max") if k in src})
    if "grad_clip_max" not in row:
        row["grad_clip_max"] = 0.0 if family == "gru" else 10.0
    return row


def _bio_row(src: dict) -> dict:
    run_id = str(src["run_id"])
    p = int(src["pixels_per_step"])
    family = bio_family_from_run_id(run_id)
    axis = str(src.get("axis_change") or axis_from_run_id(run_id))
    row = {
        "phase": "BIO",
        "run_id": run_id,
        "cell_type": str(src["cell_type"]),
        "model_family": family,
        "pixels_per_step": p,
        "input_dim": int(src.get("input_dim", p)),
        "p": p,
        "axis_change": axis,
        "output_dir": str(bio_run_dir(family, p, axis, run_id, root=ROOT)),
        "cache_path": str(cache_path(p, root=ROOT)),
        "artifacts_dir": str(artifacts_dir(root=ROOT)),
        **BIO_DEFAULTS,
    }
    for k in (
        "lr",
        "grad_clip_max",
        "tau_source",
        "tau_config",
        "readout_pool",
        "readout_bins",
        "lambda_r",
        "lambda_z",
        "lambda_h",
        "checkpoint_every",
    ):
        if k in src:
            row[k] = src[k]
    return row


def main() -> int:
    src = json.loads(SRC.read_text(encoding="utf-8"))
    rows_by_id: dict[str, dict] = {}

    for raw in src.get("bio_runs", []):
        rid = str(raw["run_id"])
        p = int(raw["pixels_per_step"])
        if rid not in FINAL_RUN_IDS:
            continue
        if p == 28 and str(raw.get("axis_change", axis_from_run_id(rid))) not in P28_AXES:
            continue
        rows_by_id[rid] = _bio_row(raw)

    for raw in src.get("art_runs", []):
        rid = str(raw["run_id"])
        if rid not in FINAL_RUN_IDS:
            continue
        if pixels_from_run_id(rid) not in (14, 28):
            continue
        rows_by_id[rid] = _art_row(raw)

    for manifest in (P14_BIO_GRU, P14_BIO_RNN):
        if not manifest.is_file():
            continue
        for raw in json.loads(manifest.read_text(encoding="utf-8")).get("runs", []):
            rid = str(raw["run_id"])
            if rid in FINAL_RUN_IDS:
                rows_by_id[rid] = _bio_row(raw)

    if P14_ART.is_file():
        for raw in json.loads(P14_ART.read_text(encoding="utf-8")).get("runs", []):
            rid = str(raw["run_id"])
            if rid in FINAL_RUN_IDS:
                rows_by_id[rid] = _art_row(raw)

    missing = FINAL_RUN_IDS - set(rows_by_id)
    if missing:
        print("warning: missing manifest rows for:", sorted(missing), file=sys.stderr)

    runs = [rows_by_id[rid] for rid in sorted(rows_by_id) if rid in FINAL_RUN_IDS]
    payload = {
        "grid": "final_h512_master",
        "scope": "H512 p28 (7 axes) + p14 baseline; gru/rnn bio + art B-match",
        "run_count": len(runs),
        "runs": runs,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(runs)} runs)")
    for rid in sorted(FINAL_RUN_IDS):
        print(f"  {rid} -> {canonical_run_dir(rid, root=ROOT)}")
    return 0 if len(runs) == len(FINAL_RUN_IDS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
