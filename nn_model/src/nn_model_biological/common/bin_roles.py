"""Population bin roles and unit-level masks / static slice indices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from nn_model.topology import cell_class_from_bin_label

_DEFAULT_THALAMIC_TARGETS = ("L4_PC", "L6_PC")
_DEFAULT_READOUT_BINS = ("L23_PC", "L5_PC")


@dataclass(frozen=True)
class BinRoles:
    pv_bins: tuple[int, ...]
    sst_bins: tuple[int, ...]
    vip_bins: tuple[int, ...]
    pc_bins: tuple[int, ...]


@dataclass(frozen=True)
class ReadoutSlices:
    """Contiguous (start, end) ranges for each readout bin and total dimension.

    Legacy fields ``r0_l23``, ``r1_l23``, ``r0_l5``, ``r1_l5`` are kept for
    backward compatibility; ``ranges`` is the general-purpose list.
    """

    r0_l23: int
    r1_l23: int
    r0_l5: int
    r1_l5: int
    d_ro: int
    ranges: tuple[tuple[int, int], ...] = ()


def bin_index_for_label(labels: list[str], want: str) -> int:
    for i, lab in enumerate(labels):
        if lab == want:
            return i
    raise ValueError(f"label {want!r} not in {labels}")


def unit_slice(offsets: np.ndarray | torch.Tensor, bin_index: int) -> tuple[int, int]:
    """Return integer (start, end) for units in bin ``bin_index``."""
    if isinstance(offsets, torch.Tensor):
        s0 = int(offsets[bin_index].item())
        s1 = int(offsets[bin_index + 1].item())
    else:
        s0 = int(offsets[bin_index])
        s1 = int(offsets[bin_index + 1])
    return s0, s1


def row_mask_from_bins(
    offsets: torch.Tensor,
    bin_indices: tuple[int, ...],
    *,
    H: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Length-``H`` row mask: 1 on target units in listed bins (thalamic postsynaptic rows)."""
    mask = torch.zeros(H, device=device, dtype=dtype)
    off = offsets.cpu().numpy() if isinstance(offsets, torch.Tensor) else offsets
    for b in bin_indices:
        s0, s1 = int(off[b]), int(off[b + 1])
        mask[s0:s1] = 1.0
    return mask


def column_mask_from_bins(
    offsets: torch.Tensor,
    bin_indices: tuple[int, ...],
    *,
    H: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Length-``H`` column mask: 1 on presynaptic units in listed bins."""
    return row_mask_from_bins(
        offsets, bin_indices, H=H, device=device, dtype=dtype
    )


def bin_roles_from_labels(src_labels: list[str]) -> BinRoles:
    pv, sst, vip, pc = [], [], [], []
    for b, lab in enumerate(src_labels):
        cls = cell_class_from_bin_label(lab)
        if cls == "PV":
            pv.append(b)
        elif cls == "SST":
            sst.append(b)
        elif cls == "VIP":
            vip.append(b)
        elif cls == "PC":
            pc.append(b)
    return BinRoles(
        pv_bins=tuple(pv),
        sst_bins=tuple(sst),
        vip_bins=tuple(vip),
        pc_bins=tuple(pc),
    )


def readout_slices_from_labels(
    offsets: np.ndarray | torch.Tensor,
    src_labels: list[str],
    bins: tuple[str, ...] | None = None,
) -> ReadoutSlices:
    """Static int slices for readout bins (computed once at init).

    Parameters
    ----------
    bins : optional tuple of bin labels.  Defaults to ``("L23_PC", "L5_PC")``.
    """
    if bins is None:
        bins = _DEFAULT_READOUT_BINS

    ranges: list[tuple[int, int]] = []
    d_ro = 0
    for label in bins:
        b = bin_index_for_label(src_labels, label)
        r0, r1 = unit_slice(offsets, b)
        ranges.append((r0, r1))
        d_ro += r1 - r0

    # Populate legacy fields when the default 2-bin readout is used
    if len(ranges) >= 2 and bins[:2] == _DEFAULT_READOUT_BINS[:2]:
        r0_l23, r1_l23 = ranges[0]
        r0_l5, r1_l5 = ranges[1]
    elif len(ranges) >= 2:
        r0_l23, r1_l23 = ranges[0]
        r0_l5, r1_l5 = ranges[1]
    elif len(ranges) == 1:
        r0_l23, r1_l23 = ranges[0]
        r0_l5, r1_l5 = 0, 0
    else:
        r0_l23 = r1_l23 = r0_l5 = r1_l5 = 0

    return ReadoutSlices(
        r0_l23=r0_l23,
        r1_l23=r1_l23,
        r0_l5=r0_l5,
        r1_l5=r1_l5,
        d_ro=d_ro,
        ranges=tuple(ranges),
    )


def thalamic_target_bin_indices(
    src_labels: list[str],
    targets: tuple[str, ...] | None = None,
) -> tuple[int, ...]:
    """Bin indices receiving thalamic drive.

    Parameters
    ----------
    targets : optional tuple of bin labels.  Defaults to ``("L4_PC", "L6_PC")``.
    """
    if targets is None:
        targets = _DEFAULT_THALAMIC_TARGETS
    return tuple(bin_index_for_label(src_labels, t) for t in targets)
