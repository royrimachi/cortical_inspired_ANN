#!/usr/bin/env python3
"""Build grids/fashion_h512_p14/manifest.json (4 baseline runs, Fashion-MNIST p=14)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_layout import (  # noqa: E402
    FASHION_P14_RUN_IDS,
    art_fashion_run_dir,
    artifacts_dir,
    bio_fashion_run_dir,
    fashion_cache_path,
)

OUT = Path(__file__).resolve().parent / "manifest.json"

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


def main() -> int:
    p = 14
    art_dir = artifacts_dir(root=ROOT)
    cache = fashion_cache_path(p, root=ROOT)

    rows: list[dict] = []

    gru_bio_id = "gru_bio_H512_p14_fashion_fixedk_pure_builtin_baseline"
    rnn_bio_id = "rnn_bio_full_H512_p14_fashion_fixedk_pure_builtin_baseline"
    art_gru_id = "art_gru_H512_p14_fashion_B8871"
    art_rnn_id = "art_rnn_H512_p14_fashion_B7847"

    assert set(FASHION_P14_RUN_IDS) == {gru_bio_id, rnn_bio_id, art_gru_id, art_rnn_id}

    rows.append(
        {
            "phase": "BIO",
            "run_id": gru_bio_id,
            "cell_type": "gru_bio",
            "model_family": "gru",
            "dataset": "fashion_mnist",
            "pixels_per_step": p,
            "input_dim": p,
            "p": p,
            "axis_change": "fashion_baseline",
            "output_dir": str(bio_fashion_run_dir("gru", p, gru_bio_id, root=ROOT)),
            "cache_path": str(cache),
            "artifacts_dir": str(art_dir),
            "lr": 0.001,
            "grad_clip_max": 0.0,
            **BIO_DEFAULTS,
        }
    )
    rows.append(
        {
            "phase": "BIO",
            "run_id": rnn_bio_id,
            "cell_type": "rnn_bio_full",
            "model_family": "rnnfull",
            "dataset": "fashion_mnist",
            "pixels_per_step": p,
            "input_dim": p,
            "p": p,
            "axis_change": "fashion_baseline",
            "output_dir": str(bio_fashion_run_dir("rnnfull", p, rnn_bio_id, root=ROOT)),
            "cache_path": str(cache),
            "artifacts_dir": str(art_dir),
            "lr": 0.005,
            "grad_clip_max": 10.0,
            **BIO_DEFAULTS,
        }
    )
    rows.append(
        {
            "phase": "ART",
            "run_id": art_gru_id,
            "model_type": "gru",
            "model_family": "gru",
            "dataset": "fashion_mnist",
            "pixels_per_step": p,
            "input_dim": p,
            "p": p,
            "axis_change": "fashion_baseline",
            "reference_target_B": 8871,
            "hidden_size": 36,
            "solved_trainable": 8902,
            "abs_delta_vs_B": 31,
            "linked_bio_run_ids": [gru_bio_id],
            "output_dir": str(art_fashion_run_dir("gru", p, 8871, art_gru_id, root=ROOT)),
            "cache_path": str(cache),
            "artifacts_dir": str(art_dir),
            "lr": 0.001,
            "grad_clip_max": 0.0,
            **ART_DEFAULTS,
        }
    )
    rows.append(
        {
            "phase": "ART",
            "run_id": art_rnn_id,
            "model_type": "rnn",
            "model_family": "rnn",
            "dataset": "fashion_mnist",
            "pixels_per_step": p,
            "input_dim": p,
            "p": p,
            "axis_change": "fashion_baseline",
            "reference_target_B": 7847,
            "hidden_size": 56,
            "solved_trainable": 7794,
            "abs_delta_vs_B": 53,
            "linked_bio_run_ids": [rnn_bio_id],
            "output_dir": str(art_fashion_run_dir("rnn", p, 7847, art_rnn_id, root=ROOT)),
            "cache_path": str(cache),
            "artifacts_dir": str(art_dir),
            "lr": 0.001,
            "grad_clip_max": 10.0,
            **ART_DEFAULTS,
        }
    )

    payload = {
        "grid": "fashion_h512_p14",
        "scope": "Fashion-MNIST p14 baselines; same H512 connectivity + MNIST perm_784",
        "run_count": len(rows),
        "runs": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
