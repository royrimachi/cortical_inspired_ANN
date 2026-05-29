"""Load cortical_v2_prep topology and W_bio blocks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class V2Topology:
    n_per_bin: np.ndarray
    offsets: np.ndarray
    M: np.ndarray
    dale_sign: np.ndarray
    src_labels: list[str]
    tgt_labels: list[str]
    w_bio_blocks: dict[str, torch.Tensor]
    H: int
    num_bins: int
    manifest: dict[str, Any]
    within_masks: dict[str, torch.Tensor] | None = None


def load_v2_artifacts(artifacts_dir: Path) -> V2Topology:
    art = Path(artifacts_dir).resolve()
    topo = torch.load(art / "topology.pt", map_location="cpu", weights_only=True)
    dense_path = art / "connectivity_dense.pt"
    if dense_path.is_file():
        dense = torch.load(dense_path, map_location="cpu", weights_only=True)
        blocks = torch.load(art / "w_bio_blocks.pt", map_location="cpu", weights_only=True)
        within_path = art / "within_masks.pt"
        within_masks = (
            torch.load(within_path, map_location="cpu", weights_only=True)
            if within_path.is_file()
            else None
        )
    else:
        blocks = torch.load(art / "w_bio_blocks.pt", map_location="cpu", weights_only=True)
        within_path = art / "within_masks.pt"
        within_masks = (
            torch.load(within_path, map_location="cpu", weights_only=True)
            if within_path.is_file()
            else None
        )
    manifest = json.loads((art / "manifest.json").read_text(encoding="utf-8"))

    for key in ("layout", "w_bio_presigned", "v2_must_not_reapply_dale"):
        if key in manifest and key == "layout":
            if manifest["layout"] != "column_vector":
                raise ValueError(f"expected column_vector layout, got {manifest['layout']}")
        elif key in manifest and not manifest.get(key):
            raise ValueError(f"manifest missing required flag {key}={manifest.get(key)}")

    if not manifest.get("w_bio_presigned"):
        raise ValueError("w_bio_presigned must be true in manifest")

    n_per_bin = topo["n_per_bin"].numpy().astype(np.int64)
    offsets = topo["offsets"].numpy().astype(np.int64)
    M = topo["M"].numpy().astype(bool)
    dale = topo["dale_sign"].numpy().astype(np.float64)
    H = int(n_per_bin.sum())
    if int(offsets[-1]) != H:
        raise ValueError("offsets[-1] != sum(n_per_bin)")

    return V2Topology(
        n_per_bin=n_per_bin,
        offsets=offsets,
        M=M,
        dale_sign=dale,
        src_labels=list(topo["src_labels"]),
        tgt_labels=list(topo.get("tgt_labels", topo["src_labels"])),
        w_bio_blocks=blocks,
        within_masks=within_masks,
        H=H,
        num_bins=int(M.shape[0]),
        manifest=manifest,
    )
