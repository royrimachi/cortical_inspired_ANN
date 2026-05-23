"""Shared fixtures for V2 cell tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from nn_model_biological.common.artifacts import V2Topology, load_v2_artifacts
from nn_model_biological.config import BioCellConfig


def _toy_topology() -> V2Topology:
    """4 bins: PC0, PV1, SST2, PC3 with a few active blocks."""
    n_per_bin = np.array([4, 2, 2, 4], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(n_per_bin)])
    H = int(n_per_bin.sum())
    M = np.zeros((4, 4), dtype=bool)
    M[0, 1] = M[1, 0] = M[2, 0] = M[0, 3] = M[3, 0] = True
    dale = np.array([1.0, -1.0, -1.0, 1.0])
    labels = ["L23_PC", "L23_PV", "L23_SST", "L4_PC"]
    blocks: dict[str, torch.Tensor] = {}
    rng = np.random.default_rng(0)
    for s in range(4):
        for t in range(4):
            if not M[s, t]:
                continue
            nt, ns = int(n_per_bin[t]), int(n_per_bin[s])
            mag = 0.5 + 0.1 * rng.standard_normal((nt, ns))
            mag = np.abs(mag) + 0.01
            W = float(dale[s]) * mag
            blocks[f"s_{s:02d}_t_{t:02d}"] = torch.from_numpy(W.astype(np.float32))
    return V2Topology(
        n_per_bin=n_per_bin,
        offsets=offsets,
        M=M,
        dale_sign=dale,
        src_labels=labels,
        tgt_labels=labels,
        w_bio_blocks=blocks,
        H=H,
        num_bins=4,
        manifest={
            "layout": "column_vector",
            "w_bio_presigned": True,
            "v2_must_not_reapply_dale": True,
        },
    )


@pytest.fixture
def toy_topo() -> V2Topology:
    return _toy_topology()


def _m2_toy_topology() -> V2Topology:
    """6 bins for M2 I/O: thalamic L4/L6 PC, readout L23/L5 PC."""
    n_per_bin = np.array([4, 2, 2, 3, 3, 3], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(n_per_bin)])
    H = int(n_per_bin.sum())
    M = np.zeros((6, 6), dtype=bool)
    M[0, 1] = M[1, 0] = M[2, 0] = M[0, 3] = M[3, 0] = M[4, 0] = M[0, 5] = M[5, 0] = True
    dale = np.array([1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
    labels = ["L23_PC", "L23_PV", "L23_SST", "L4_PC", "L6_PC", "L5_PC"]
    blocks: dict[str, torch.Tensor] = {}
    rng = np.random.default_rng(1)
    for s in range(6):
        for t in range(6):
            if not M[s, t]:
                continue
            nt, ns = int(n_per_bin[t]), int(n_per_bin[s])
            mag = 0.5 + 0.1 * rng.standard_normal((nt, ns))
            mag = np.abs(mag) + 0.01
            W = float(dale[s]) * mag
            blocks[f"s_{s:02d}_t_{t:02d}"] = torch.from_numpy(W.astype(np.float32))
    return V2Topology(
        n_per_bin=n_per_bin,
        offsets=offsets,
        M=M,
        dale_sign=dale,
        src_labels=labels,
        tgt_labels=labels,
        w_bio_blocks=blocks,
        H=H,
        num_bins=6,
        manifest={
            "layout": "column_vector",
            "w_bio_presigned": True,
            "v2_must_not_reapply_dale": True,
        },
    )


@pytest.fixture
def m2_toy_topo() -> V2Topology:
    return _m2_toy_topology()


@pytest.fixture
def toy_cell(toy_topo: V2Topology) -> torch.nn.Module:
    from nn_model_biological.gru_bio.cell import CorticallyGatedResidualGRUCell

    cfg = BioCellConfig(fan_in_normalize=False, leak_enabled=True)
    return CorticallyGatedResidualGRUCell(toy_topo, cfg, device="cpu")


@pytest.fixture
def prod_artifacts_dir() -> Path | None:
    p = (
        Path(__file__).resolve().parents[2]
        / ".."
        / "cortical_v2_prep"
        / "artifacts"
    ).resolve()
    if (p / "topology.pt").is_file():
        return p
    alt = Path(__file__).resolve().parents[3] / "cortical_v2_prep" / "artifacts"
    if (alt / "topology.pt").is_file():
        return alt
    return None


@pytest.fixture
def prod_topo(prod_artifacts_dir: Path | None) -> V2Topology | None:
    if prod_artifacts_dir is None:
        return None
    return load_v2_artifacts(prod_artifacts_dir)
