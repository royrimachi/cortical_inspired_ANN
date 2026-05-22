"""Topology extraction entrypoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from cortical_v2_prep.allocate_bins import allocate_n_per_bin, offsets_from_n_per_bin
from cortical_v2_prep.blueprint_io import (
    block_mask_from_p_density,
    dale_sign_from_src_labels,
    load_blueprint_matrices,
    n_src_per_bin,
)
from cortical_v2_prep.config import PrepConfig
from cortical_v2_prep.w_bio_init import audit_csv_weights, init_w_bio_blocks, sign_audit_report


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_extract(cfg: PrepConfig) -> dict[str, Any]:
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cfg.blueprint_csv
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    matrices = load_blueprint_matrices(csv_path)
    B = int(matrices["num_bins"])
    N_raw = n_src_per_bin(matrices)
    N_native = int(N_raw.sum())
    n_per_bin = allocate_n_per_bin(N_raw, H_ceiling=cfg.H_ceiling, n_floor=cfg.n_floor)
    offsets = offsets_from_n_per_bin(n_per_bin)
    H = int(n_per_bin.sum())

    mask = block_mask_from_p_density(matrices["p_density"], cfg.tau_mask)
    dale_sign = dale_sign_from_src_labels(matrices["src_labels"])
    weight_audit = audit_csv_weights(matrices["mu_weight"])

    blocks = init_w_bio_blocks(
        matrices,
        mask,
        n_per_bin,
        dale_sign,
        seed=cfg.w_bio_seed,
        mass_min=cfg.mass_min,
        use_distance_scaling=cfg.use_distance_scaling,
        use_synapse_multiplicity=cfg.use_synapse_multiplicity,
        synapse_mult_cap=cfg.synapse_mult_cap,
        spatial_lambda=cfg.spatial_lambda,
    )

    topology = {
        "n_per_bin": torch.from_numpy(n_per_bin.astype(np.int64)),
        "offsets": torch.from_numpy(offsets.astype(np.int64)),
        "M": torch.from_numpy(mask.astype(np.bool_)),
        "dale_sign": torch.from_numpy(dale_sign.astype(np.float32)),
        "src_labels": matrices["src_labels"],
        "tgt_labels": matrices["tgt_labels"],
        "N_raw": torch.from_numpy(N_raw.astype(np.float64)),
        "H_ceiling": H,
        "N_native": N_native,
    }
    torch.save(topology, cfg.artifacts_dir / "topology.pt")
    torch.save(blocks, cfg.artifacts_dir / "w_bio_blocks.pt")

    csv_hash = sha256_file(csv_path)
    manifest: dict[str, Any] = {
        "blueprint_csv": str(csv_path),
        "csv_sha256": csv_hash,
        "tau_mask": cfg.tau_mask,
        "H_ceiling": H,
        "N_native": N_native,
        "compression_ratio": N_native / max(H, 1),
        "n_floor": cfg.n_floor,
        "num_bins": B,
        "n_per_bin": n_per_bin.tolist(),
        "offsets": offsets.tolist(),
        "src_labels": matrices["src_labels"],
        "active_blocks": int(mask.sum()),
        "layout": "column_vector",
        "multiply": "W_st @ h_s_segment",
        "block_shape": ["n_tgt", "n_src"],
        "w_bio_presigned": True,
        "dale_applied_at_extract": True,
        "v2_must_not_reapply_dale": True,
        "w_bio_seed": cfg.w_bio_seed,
        "use_distance_scaling": cfg.use_distance_scaling,
        "use_synapse_multiplicity": cfg.use_synapse_multiplicity,
        **weight_audit,
    }
    (cfg.artifacts_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = _format_summary(cfg, manifest, matrices, mask, n_per_bin, N_raw, blocks)
    sign_lines = sign_audit_report(blocks, dale_sign)[:6]
    lines.extend(["", "Sample W_bio sign audit:"] + sign_lines)
    summary_text = "\n".join(lines)
    (cfg.artifacts_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)

    _plot_bin_widths(cfg, matrices["src_labels"], N_raw, n_per_bin)
    return manifest


def _format_summary(
    cfg: PrepConfig,
    manifest: dict[str, Any],
    matrices: dict[str, Any],
    mask: np.ndarray,
    n_per_bin: np.ndarray,
    N_raw: np.ndarray,
    blocks: dict[str, torch.Tensor],
) -> list[str]:
    H = int(manifest["H_ceiling"])
    lines = [
        f"blueprint_csv: {cfg.blueprint_csv}",
        f"csv_sha256: {manifest['csv_sha256']}",
        f"N_native={manifest['N_native']} H_ceiling={H} compression={manifest['compression_ratio']:.2f}x",
        f"tau_mask={cfg.tau_mask} active_blocks={manifest['active_blocks']}",
        f"csv_mu_sign_convention={manifest['csv_mu_sign_convention']} "
        f"mu_range=[{manifest['csv_mu_weight_min']:.4g}, {manifest['csv_mu_weight_max']:.4g}]",
        f"w_bio_presigned={manifest['w_bio_presigned']}",
        "",
        f"{'bin':<10} {'N_raw':>12} {'n_b':>6} {'%H':>8} slice",
        "-" * 50,
    ]
    for b, lab in enumerate(matrices["src_labels"]):
        o0 = int(np.cumsum(np.concatenate([[0], n_per_bin]))[b])
        o1 = o0 + int(n_per_bin[b])
        pct = 100.0 * int(n_per_bin[b]) / H
        lines.append(f"{lab:<10} {int(N_raw[b]):>12} {int(n_per_bin[b]):>6} {pct:>7.2f}% [{o0}:{o1})")
    lines.append("-" * 50)
    lines.append(f"{'TOTAL':<10} {int(N_raw.sum()):>12} {H:>6} {100.0:>7.2f}%")
    return lines


def _plot_bin_widths(cfg: PrepConfig, labels: list[str], N_raw: np.ndarray, n_per_bin: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(labels))
    axes[0].bar(x, N_raw, color="steelblue")
    axes[0].set_title("Native N_raw per bin")
    axes[0].set_xticks(x, labels, rotation=90, fontsize=7)
    axes[1].bar(x, n_per_bin, color="coral")
    axes[1].set_title(f"Scaled n_b (H={int(n_per_bin.sum())})")
    axes[1].set_xticks(x, labels, rotation=90, fontsize=7)
    fig.tight_layout()
    fig.savefig(cfg.artifacts_dir / "bin_widths.png", dpi=120)
    plt.close(fig)
