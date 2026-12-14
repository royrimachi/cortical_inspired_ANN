#!/usr/bin/env python3
"""Build PC1/PC2 manifests for H512 p=28 gru_bio remaining axes (2+2 split)."""

from __future__ import annotations

import json
from pathlib import Path

NN_MODEL_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = Path(__file__).resolve().parent
GRIDS_ROOT = SPLIT_DIR.parent
FINAL_MANIFEST = GRIDS_ROOT / "old_grids" / "sources" / "final_h512_run_manifest.json"

CELL_TYPE = "gru_bio"
EXCLUDE_AXES = frozenset({"baseline", "lr_down", "lr_up", "p16"})
PC1_AXES = frozenset({"lambda_half", "pool_mean_tail"})
PC2_AXES = frozenset({"tau_extracted", "output_pc_minus_l4"})
CHECKPOINT_EVERY = 25

AXIS_RUN_GROUP: dict[str, str] = {
    "tau_extracted": "H512_p28_fixedk_pure_tau_axis",
    "lambda_half": "H512_p28_fixedk_pure_lambda_axis",
    "output_pc_minus_l4": "H512_p28_fixedk_pure_output_axis",
    "pool_mean_tail": "H512_p28_fixedk_pure_pool_axis",
}

TRAINING_KEYS = (
    "phase",
    "run_id",
    "axis_change",
    "model_family",
    "cell_type",
    "H_tag",
    "artifacts_dir",
    "cache_path",
    "pixels_per_step",
    "input_dim",
    "input_bins",
    "readout_bins",
    "readout_pool",
    "readout_tail_steps",
    "tau_source",
    "tau_config",
    "lr",
    "weight_decay",
    "batch_size",
    "grad_clip_max",
    "lambda_r",
    "lambda_z",
    "lambda_h",
    "lambda_rec",
    "epochs",
    "early_stop_patience",
    "early_stop_min_epochs",
    "early_stop_min_delta",
    "safety_min_epochs",
    "safety_memorization_train_acc",
    "safety_memorization_gap",
    "safety_val_collapse_acc",
    "safety_val_collapse_after_epoch",
    "seed",
    "save_last_each_epoch",
    "allow_hparam_override",
    "log_every_batches",
    "max_train_batches",
    "max_val_batches",
    "device",
)


def _bio_row_to_launch(row: dict) -> dict:
    axis = str(row["axis_change"])
    if axis not in AXIS_RUN_GROUP:
        raise KeyError(f"unknown axis_change {axis!r} for {row['run_id']}")
    family = str(row["model_family"])
    run_group = AXIS_RUN_GROUP[axis]
    out = {k: row[k] for k in TRAINING_KEYS if k in row}
    out["axis_stage"] = "gru_remaining_axes"
    out["run_group"] = run_group
    out["checkpoint_every"] = CHECKPOINT_EVERY
    bio_root = NN_MODEL_ROOT / "runs" / "biological" / family / run_group
    out["output_dir"] = str(bio_root / str(row["run_id"]))
    return out


def _filter_gru_runs(bio_runs: list[dict]) -> list[dict]:
    out = []
    for row in bio_runs:
        if str(row.get("cell_type")) != CELL_TYPE:
            continue
        if int(row.get("pixels_per_step", 0)) != 28:
            continue
        if str(row.get("axis_change")) in EXCLUDE_AXES:
            continue
        out.append(row)
    return out


def _build_manifest(
    axes: frozenset[str], *, machine: str, grid_name: str, runs: list[dict]
) -> dict:
    selected = [r for r in runs if str(r["axis_change"]) in axes]
    selected.sort(key=lambda r: str(r["run_id"]))
    expected = axes - {str(r["axis_change"]) for r in selected}
    if expected:
        raise RuntimeError(f"{machine}: missing axes {sorted(expected)}")
    return {
        "grid": grid_name,
        "machine": machine,
        "cell_type": CELL_TYPE,
        "checkpoint_every": CHECKPOINT_EVERY,
        "runs": [_bio_row_to_launch(r) for r in selected],
    }


def main() -> None:
    payload = json.loads(FINAL_MANIFEST.read_text(encoding="utf-8"))
    remaining = _filter_gru_runs(payload["bio_runs"])

    pc1 = _build_manifest(
        PC1_AXES,
        machine="PC1",
        grid_name="h512_p28_gru_remaining_axes_pc1",
        runs=remaining,
    )
    pc2 = _build_manifest(
        PC2_AXES,
        machine="PC2",
        grid_name="h512_p28_gru_remaining_axes_pc2",
        runs=remaining,
    )

    pc1_path = SPLIT_DIR / "pc1_manifest.json"
    pc2_path = SPLIT_DIR / "pc2_manifest.json"
    pc1_path.write_text(json.dumps(pc1, indent=2) + "\n", encoding="utf-8")
    pc2_path.write_text(json.dumps(pc2, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {pc1_path} ({len(pc1['runs'])} runs)")
    print(f"wrote {pc2_path} ({len(pc2['runs'])} runs)")
    for manifest, label in ((pc1, "PC1"), (pc2, "PC2")):
        for r in manifest["runs"]:
            print(
                f"  [{label}] {r['run_id']} axis={r['axis_change']} "
                f"ckpt_every={r['checkpoint_every']}"
            )


if __name__ == "__main__":
    main()
