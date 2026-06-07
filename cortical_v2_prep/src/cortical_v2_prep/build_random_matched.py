"""Build global 512×512 random-scatter artifacts from a brain reference tree."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Gate strata for GRU plasticity (column masks); RNN-full uses pc only.
GRU_GATE_KEYS = ("pv", "sst", "vip", "pc")


def _parse_block_key(key: str) -> tuple[int, int]:
    parts = key.split("_")
    return int(parts[1]), int(parts[3])


def _stitch_dense(
    blocks: dict[str, torch.Tensor],
    within_masks: dict[str, torch.Tensor],
    offsets: np.ndarray,
    m_bin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Stitch blocks to dense [H,H] (rows=target, cols=source)."""
    h = int(offsets[-1])
    w = np.zeros((h, h), dtype=np.float32)
    m = np.zeros((h, h), dtype=bool)
    for key in sorted(blocks.keys()):
        s, t = _parse_block_key(key)
        s0, s1 = int(offsets[s]), int(offsets[s + 1])
        t0, t1 = int(offsets[t]), int(offsets[t + 1])
        blk = blocks[key].detach().cpu().numpy()
        w[t0:t1, s0:s1] = blk
        if key in within_masks:
            mk = within_masks[key].detach().cpu().numpy().astype(bool)
            m[t0:t1, s0:s1] = mk
        else:
            m[t0:t1, s0:s1] = blk != 0
    return w, m


def _dense_to_blocks(
    w_dense: np.ndarray,
    m_dense: np.ndarray,
    offsets: np.ndarray,
    num_bins: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    blocks: dict[str, torch.Tensor] = {}
    masks: dict[str, torch.Tensor] = {}
    for s in range(num_bins):
        s0, s1 = int(offsets[s]), int(offsets[s + 1])
        for t in range(num_bins):
            t0, t1 = int(offsets[t]), int(offsets[t + 1])
            w_sl = w_dense[t0:t1, s0:s1]
            m_sl = m_dense[t0:t1, s0:s1]
            if not m_sl.any():
                continue
            key = f"s_{s:02d}_t_{t:02d}"
            blocks[key] = torch.from_numpy(w_sl.astype(np.float32))
            masks[key] = torch.from_numpy(m_sl.astype(bool))
    return blocks, masks


def _column_mask_np(
    offsets: np.ndarray,
    bin_indices: tuple[int, ...],
    *,
    h: int,
) -> np.ndarray:
    col = np.zeros(h, dtype=bool)
    for b in bin_indices:
        col[int(offsets[b]) : int(offsets[b + 1])] = True
    return col


def _gru_col_masks(src_labels: list[str], offsets: np.ndarray) -> dict[str, np.ndarray]:
    import sys

    nn_root = Path(__file__).resolve().parents[2].parent / "nn_model"
    if str(nn_root / "src") not in sys.path:
        sys.path.insert(0, str(nn_root / "src"))
    from nn_model_biological.common.bin_roles import bin_roles_from_labels

    roles = bin_roles_from_labels(src_labels)
    h = int(offsets[-1])
    return {
        "pv": _column_mask_np(offsets, roles.pv_bins, h=h),
        "sst": _column_mask_np(offsets, roles.sst_bins, h=h),
        "vip": _column_mask_np(offsets, roles.vip_bins, h=h),
        "pc": _column_mask_np(offsets, roles.pc_bins, h=h),
    }


def _brain_positions_by_gate(m0: np.ndarray, col_masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return per-gate (N,2) int array of [row,col] brain active sites."""
    active = np.argwhere(m0)
    out: dict[str, list[list[int]]] = {k: [] for k in col_masks}
    for i, j in active:
        i, j = int(i), int(j)
        for gate, col in col_masks.items():
            if col[j]:
                out[gate].append([i, j])
                break
    return {g: np.array(v, dtype=np.int64) if v else np.zeros((0, 2), dtype=np.int64) for g, v in out.items()}


def _sample_stratified_positions(
    h: int,
    col_masks: dict[str, np.ndarray],
    counts: dict[str, int],
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample disjoint (row,col) positions per gate column stratum."""
    used = np.zeros((h, h), dtype=bool)
    chosen: list[list[int]] = []

    for gate in GRU_GATE_KEYS:
        n_need = int(counts[gate])
        if n_need == 0:
            continue
        col = col_masks[gate]
        eligible = np.zeros((h, h), dtype=bool)
        eligible[:, col] = True
        eligible &= ~used
        candidates = np.argwhere(eligible)
        if len(candidates) < n_need:
            raise ValueError(
                f"gate {gate}: need {n_need} positions, only {len(candidates)} candidates"
            )
        pick = rng.choice(len(candidates), size=n_need, replace=False)
        for idx in pick:
            i, j = int(candidates[idx, 0]), int(candidates[idx, 1])
            used[i, j] = True
            chosen.append([i, j])

    return np.array(chosen, dtype=np.int64)


def _bin_pair_for_ij(i: int, j: int, offsets: np.ndarray) -> tuple[int, int]:
    """Return (src_bin, tgt_bin) for dense index row=i tgt, col=j src."""
    b = len(offsets) - 1
    s = t = -1
    for k in range(b):
        if int(offsets[k]) <= j < int(offsets[k + 1]):
            s = k
        if int(offsets[k]) <= i < int(offsets[k + 1]):
            t = k
    if s < 0 or t < 0:
        raise ValueError(f"cannot map ({i},{j}) to bins")
    return s, t


def _build_random_dense(
    w0: np.ndarray,
    m0: np.ndarray,
    src_labels: list[str],
    offsets: np.ndarray,
    *,
    position_seed: int,
    value_seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    h = int(w0.shape[0])
    vals = w0[m0].astype(np.float64).copy()
    if vals.size == 0:
        raise ValueError("reference M_dense has zero active sites")

    col_masks = _gru_col_masks(src_labels, offsets)
    brain_by_gate = _brain_positions_by_gate(m0, col_masks)
    counts = {g: int(brain_by_gate[g].shape[0]) for g in GRU_GATE_KEYS}
    if sum(counts.values()) != int(m0.sum()):
        raise ValueError(
            f"gate partition does not cover M_dense: sum(counts)={sum(counts.values())} "
            f"nnz={int(m0.sum())}"
        )

    brain_edges: list[tuple[int, int]] = []
    for gate in GRU_GATE_KEYS:
        for row in brain_by_gate[gate]:
            brain_edges.append((int(row[0]), int(row[1])))

    rng_pos = np.random.default_rng(int(position_seed))
    positions = _sample_stratified_positions(h, col_masks, counts, rng=rng_pos)
    if positions.shape[0] != len(brain_edges):
        raise ValueError("brain edge list length != sampled positions")

    rng_val = np.random.default_rng(int(value_seed))
    perm = rng_val.permutation(len(vals))
    shuffled = vals[perm]

    m_new = np.zeros((h, h), dtype=bool)
    w_new = np.zeros((h, h), dtype=np.float32)
    m_new[positions[:, 0], positions[:, 1]] = True
    w_new[positions[:, 0], positions[:, 1]] = shuffled.astype(np.float32)

    remap_brain_bins: list[list[int]] = []
    remap_random_bins: list[list[int]] = []
    for (bi, bj), (ri, rj) in zip(brain_edges, positions, strict=True):
        remap_brain_bins.append(list(_bin_pair_for_ij(bi, bj, offsets)))
        remap_random_bins.append(list(_bin_pair_for_ij(int(ri), int(rj), offsets)))

    meta = {
        "total_nnz": int(m_new.sum()),
        "brain_nnz": int(m0.sum()),
        "gate_counts": counts,
        "positions_disjoint_gates": True,
        "remap_brain_bins": remap_brain_bins,
        "remap_random_bins": remap_random_bins,
    }
    return w_new, m_new, meta


def _bin_nnz_grid(m_dense: np.ndarray, offsets: np.ndarray, num_bins: int) -> np.ndarray:
    grid = np.zeros((num_bins, num_bins), dtype=np.float64)
    for s in range(num_bins):
        s0, s1 = int(offsets[s]), int(offsets[s + 1])
        for t in range(num_bins):
            t0, t1 = int(offsets[t]), int(offsets[t + 1])
            grid[t, s] = float(m_dense[t0:t1, s0:s1].sum())
    return grid


def _ledger_b(artifacts_dir: Path, cell_type: str) -> int:
    nn_root = artifacts_dir.resolve().parents[1] / "nn_model"
    if str(nn_root / "src") not in sys.path:
        sys.path.insert(0, str(nn_root / "src"))
    from nn_model.benchmark.param_ledger import ledger_cortical
    from nn_model_biological.config import BioCellConfig, BioModelConfig
    from nn_model_biological.common.task_model import PMNISTBioModel

    cfg = BioModelConfig(
        cell=BioCellConfig(cell_type=cell_type, artifacts_dir=artifacts_dir),
        input_dim=28,
        pixels_per_step=28,
    )
    model = PMNISTBioModel.from_artifacts(artifacts_dir, cfg, device="cpu")
    return int(ledger_cortical(model).gradient_active)


def _link_caches(reference: Path, output: Path) -> None:
    for p in (14, 28):
        src = reference / f"pmnist_cache_p{p}.pt"
        dst = output / f"pmnist_cache_p{p}.pt"
        if not src.is_file():
            continue
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())


def run_build_random_matched(
    reference_dir: Path,
    output_dir: Path,
    *,
    mask_seed: int = 4242,
    w_shuffle_seed: int = 4343,
) -> dict[str, Any]:
    reference_dir = reference_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    topology = torch.load(reference_dir / "topology.pt", map_location="cpu", weights_only=True)
    ref_masks: dict[str, torch.Tensor] = torch.load(
        reference_dir / "within_masks.pt", map_location="cpu", weights_only=True
    )
    ref_blocks: dict[str, torch.Tensor] = torch.load(
        reference_dir / "w_bio_blocks.pt", map_location="cpu", weights_only=True
    )
    ref_manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))

    offsets = topology["offsets"].numpy().astype(np.int64)
    m_bin = topology["M"].numpy().astype(bool)
    src_labels = list(topology["src_labels"])
    num_bins = int(m_bin.shape[0])

    w0, m0 = _stitch_dense(ref_blocks, ref_masks, offsets, m_bin)
    w_new, m_new, scatter_meta = _build_random_dense(
        w0,
        m0,
        src_labels,
        offsets,
        position_seed=mask_seed,
        value_seed=w_shuffle_seed,
    )

    if int(m_new.sum()) != int(m0.sum()):
        raise ValueError(f"nnz mismatch: brain={int(m0.sum())} random={int(m_new.sum())}")

    brain_bin = _bin_nnz_grid(m0, offsets, num_bins)
    rand_bin = _bin_nnz_grid(m_new, offsets, num_bins)
    if np.allclose(brain_bin, rand_bin):
        raise ValueError(
            "bin×bin nnz grids are identical; global scatter did not change population layout"
        )

    new_blocks, new_masks = _dense_to_blocks(w_new, m_new, offsets, num_bins)

    torch.save(topology, output_dir / "topology.pt")
    torch.save(
        {"W_bio": torch.from_numpy(w_new), "M_dense": torch.from_numpy(m_new.astype(np.float32))},
        output_dir / "connectivity_dense.pt",
    )
    torch.save(new_masks, output_dir / "within_masks.pt")
    torch.save(new_blocks, output_dir / "w_bio_blocks.pt")

    _link_caches(reference_dir, output_dir)

    pre_manifest = {
        **ref_manifest,
        "reference_artifacts": str(reference_dir),
        "artifact_kind": "global_dense_scatter",
        "randomization": "global_dense_scatter",
        "position_seed": int(mask_seed),
        "value_shuffle_seed": int(w_shuffle_seed),
        "w_init": "global_shuffle_of_reference_nonzero_values",
        "within_realized_nnz": int(m_new.sum()),
        "scatter_meta": scatter_meta,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(pre_manifest, indent=2), encoding="utf-8"
    )

    b_ref_gru = _ledger_b(reference_dir, "gru_bio")
    b_new_gru = _ledger_b(output_dir, "gru_bio")
    b_ref_rnn = _ledger_b(reference_dir, "rnn_bio_full")
    b_new_rnn = _ledger_b(output_dir, "rnn_bio_full")

    if b_ref_gru != b_new_gru or b_ref_rnn != b_new_rnn:
        raise ValueError(
            f"gradient_active B must match exactly: "
            f"gru ref={b_ref_gru} new={b_new_gru}; rnn ref={b_ref_rnn} new={b_new_rnn}"
        )

    verify = {
        "reference_artifacts": str(reference_dir),
        "output_artifacts": str(output_dir),
        "randomization": "global_dense_scatter",
        "position_seed": int(mask_seed),
        "value_shuffle_seed": int(w_shuffle_seed),
        "total_nnz": int(m_new.sum()),
        "bin_nnz_max_abs_diff": float(np.nanmax(np.abs(brain_bin - rand_bin))),
        "gradient_active_B": {
            "gru_bio": {"reference": b_ref_gru, "random": b_new_gru, "delta": 0},
            "rnn_bio_full": {"reference": b_ref_rnn, "random": b_new_rnn, "delta": 0},
        },
        "gate_counts": scatter_meta["gate_counts"],
        "n_block_keys": len(new_blocks),
        "scatter_remap_file": "scatter_remap.pt",
    }
    (output_dir / "verify_b_match.json").write_text(
        json.dumps(verify, indent=2), encoding="utf-8"
    )
    torch.save(
        {
            "brain_bins": scatter_meta["remap_brain_bins"],
            "random_bins": scatter_meta["remap_random_bins"],
        },
        output_dir / "scatter_remap.pt",
    )

    pre_manifest["verify_b_match"] = verify["gradient_active_B"]
    (output_dir / "manifest.json").write_text(
        json.dumps(pre_manifest, indent=2), encoding="utf-8"
    )

    summary = [
        f"reference: {reference_dir}",
        f"output: {output_dir}",
        f"topology: copied unchanged",
        f"randomization: global 512×512 stratified scatter (GRU gate column strata)",
        f"total_nnz: {verify['total_nnz']}",
        f"bin_nnz max |diff|: {verify['bin_nnz_max_abs_diff']:.1f}",
        f"B gru_bio: {b_ref_gru} (exact)",
        f"B rnn_bio_full: {b_ref_rnn} (exact)",
    ]
    (output_dir / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))

    from cortical_v2_prep.visualize_random_matched import run_visualize_random_matched

    run_visualize_random_matched(reference_dir, output_dir)

    return verify
