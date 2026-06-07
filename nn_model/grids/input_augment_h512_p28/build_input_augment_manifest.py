#!/usr/bin/env python3
"""Build grids/input_augment_h512_p28/manifest.json (8 train-augment runs, p=28)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_layout import (  # noqa: E402
    INPUT_AUGMENT_RUN_IDS,
    art_run_dir,
    artifacts_dir,
    bio_run_dir,
    cache_path,
)

OUT = Path(__file__).resolve().parent / "manifest.json"

NOISE_SIGMA = 0.2
DROP_FRAC = 0.2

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
    "tau_source": "builtin",
    "tau_config": None,
    "readout_pool": "last",
    "readout_bins": ["L6_PC", "L5_PC"],
}


def _bio_row(
    run_id: str,
    *,
    family: str,
    cell_type: str,
    axis: str,
    augment: dict[str, float],
    baseline_run_id: str,
    lr: float,
    grad_clip: float,
) -> dict:
    p = 28
    art_dir = artifacts_dir(root=ROOT)
    return {
        "phase": "BIO",
        "run_id": run_id,
        "cell_type": cell_type,
        "model_family": family,
        "pixels_per_step": p,
        "input_dim": p,
        "p": p,
        "axis_change": axis,
        "reference_baseline_run_id": baseline_run_id,
        "output_dir": str(bio_run_dir(family, p, axis, run_id, root=ROOT)),  # type: ignore[arg-type]
        "cache_path": str(cache_path(p, root=ROOT)),
        "artifacts_dir": str(art_dir),
        "lr": lr,
        "grad_clip_max": grad_clip,
        "train_augment": augment,
        **BIO_DEFAULTS,
    }


def _art_row(
    run_id: str,
    *,
    family: str,
    model_type: str,
    target_b: int,
    hidden_size: int,
    solved_trainable: int,
    abs_delta: int,
    baseline_run_id: str,
    augment: dict[str, float],
    lr: float,
    grad_clip: float,
) -> dict:
    p = 28
    art_dir = artifacts_dir(root=ROOT)
    return {
        "phase": "ART",
        "run_id": run_id,
        "model_type": model_type,
        "model_family": family,
        "pixels_per_step": p,
        "input_dim": p,
        "p": p,
        "axis_change": "trainaug",
        "reference_target_B": target_b,
        "hidden_size": hidden_size,
        "solved_trainable": solved_trainable,
        "abs_delta_vs_B": abs_delta,
        "linked_bio_run_ids": [baseline_run_id],
        "reference_baseline_run_id": baseline_run_id,
        "output_dir": str(art_run_dir(family, p, target_b, run_id, root=ROOT)),
        "cache_path": str(cache_path(p, root=ROOT)),
        "artifacts_dir": str(art_dir),
        "lr": lr,
        "grad_clip_max": grad_clip,
        "train_augment": augment,
        **ART_DEFAULTS,
    }


def main() -> int:
    noise_aug = {"noise_sigma": NOISE_SIGMA, "packet_drop_frac": 0.0}
    drop_aug = {"noise_sigma": 0.0, "packet_drop_frac": DROP_FRAC}

    gru_bio_base = "gru_bio_H512_p28_fixedk_pure_builtin_baseline"
    rnn_bio_base = "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline"
    art_gru_base = "art_gru_H512_p28_B11951"
    art_rnn_base = "art_rnn_H512_p28_B10927"

    rows: list[dict] = [
        _bio_row(
            "gru_bio_H512_p28_trainaug_noise020",
            family="gru",
            cell_type="gru_bio",
            axis="trainaug_noise",
            augment=noise_aug,
            baseline_run_id=gru_bio_base,
            lr=0.001,
            grad_clip=0.0,
        ),
        _bio_row(
            "rnn_bio_full_H512_p28_trainaug_noise020",
            family="rnnfull",
            cell_type="rnn_bio_full",
            axis="trainaug_noise",
            augment=noise_aug,
            baseline_run_id=rnn_bio_base,
            lr=0.005,
            grad_clip=10.0,
        ),
        _art_row(
            "art_gru_H512_p28_trainaug_noise020_B11951",
            family="gru",
            model_type="gru",
            target_b=11951,
            hidden_size=41,
            solved_trainable=11941,
            abs_delta=10,
            baseline_run_id=art_gru_base,
            augment=noise_aug,
            lr=0.001,
            grad_clip=0.0,
        ),
        _art_row(
            "art_rnn_H512_p28_trainaug_noise020_B10927",
            family="rnn",
            model_type="rnn",
            target_b=10927,
            hidden_size=64,
            solved_trainable=10826,
            abs_delta=101,
            baseline_run_id=art_rnn_base,
            augment=noise_aug,
            lr=0.001,
            grad_clip=10.0,
        ),
        _bio_row(
            "gru_bio_H512_p28_trainaug_drop020",
            family="gru",
            cell_type="gru_bio",
            axis="trainaug_drop",
            augment=drop_aug,
            baseline_run_id=gru_bio_base,
            lr=0.001,
            grad_clip=0.0,
        ),
        _bio_row(
            "rnn_bio_full_H512_p28_trainaug_drop020",
            family="rnnfull",
            cell_type="rnn_bio_full",
            axis="trainaug_drop",
            augment=drop_aug,
            baseline_run_id=rnn_bio_base,
            lr=0.005,
            grad_clip=10.0,
        ),
        _art_row(
            "art_gru_H512_p28_trainaug_drop020_B11951",
            family="gru",
            model_type="gru",
            target_b=11951,
            hidden_size=41,
            solved_trainable=11941,
            abs_delta=10,
            baseline_run_id=art_gru_base,
            augment=drop_aug,
            lr=0.001,
            grad_clip=0.0,
        ),
        _art_row(
            "art_rnn_H512_p28_trainaug_drop020_B10927",
            family="rnn",
            model_type="rnn",
            target_b=10927,
            hidden_size=64,
            solved_trainable=10826,
            abs_delta=101,
            baseline_run_id=art_rnn_base,
            augment=drop_aug,
            lr=0.001,
            grad_clip=10.0,
        ),
    ]

    assert {r["run_id"] for r in rows} == set(INPUT_AUGMENT_RUN_IDS)

    payload = {
        "grid": "input_augment_h512_p28",
        "scope": (
            "p28 MNIST baselines with train-only input augment "
            f"(noise σ={NOISE_SIGMA}, packet silence {int(DROP_FRAC * 100)}%)"
        ),
        "run_count": len(rows),
        "runs": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
