"""Shared helpers for mock SONATA extraction tests (no PyTorch).

For low wall-clock time, prefer ``envs/bbp_env/bin/python script.py`` over
``conda run -n bbp_env python script.py`` (conda adds startup overhead).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

# brain_data_extraction/scripts/mock_extraction -> extraction root parents[2], repo root parents[3]
_EXTRACTION_ROOT = Path(__file__).resolve().parents[2]
CIRCUIT_CONFIG = (
    _EXTRACTION_ROOT / "data" / "external" / "11113043" / "O1_data" / "circuit_config.json"
)
NODE_POP = "S1nonbarrel_neurons"
INTRA_POP = "S1nonbarrel_neurons__S1nonbarrel_neurons__chemical"

# (id(pop), layer_g, cell) -> all node ids in that bin (avoid repeated full-layer scans per process).
_BIN_POOL_CACHE: dict[tuple[int, str, str], np.ndarray] = {}

LayerGroup = Literal["L23", "L4", "L5", "L6"]
CellClass = Literal["PC", "PV", "SST", "VIP"]

LAYER_GROUPS: tuple[LayerGroup, ...] = ("L23", "L4", "L5", "L6")
CELL_CLASSES: tuple[CellClass, ...] = ("PC", "PV", "SST", "VIP")
RNG_SEED = 42


def layer_group(layer: str | int | float | None) -> LayerGroup | None:
    """Map SONATA layer string to L23 / L4 / L5 / L6."""
    if layer is None:
        return None
    s = str(layer).strip()
    if s in ("2", "3"):
        return "L23"
    if s == "4":
        return "L4"
    if s == "5":
        return "L5"
    if s == "6":
        return "L6"
    return None


def classify_mtype(mtype: str | None, synapse_class: str | None) -> tuple[CellClass, bool]:
    """BBP O1 mtype/synapse_class → functional bin (first match wins).

    Returns:
        (cell_class, used_fallback). Fallback maps unknown inhibitory-like
        neurons to PV without printing (callers emit warnings).
    """
    mt = (mtype or "").upper()
    sc = (synapse_class or "").strip()

    # 1. Excitatory → PC (SSC/SBC: stellate excitatory mtypes in BBP naming)
    if sc == "EXC" or "TPC" in mt or "SSC" in mt or "SBC" in mt or "PC" in mt:
        return ("PC", False)

    # 2. PV (perisomatic)
    if "LBC" in mt or "NBC" in mt or "CHC" in mt:
        return ("PV", False)

    # 3. SST (Martinotti / double-bouquet)
    if "MC" in mt or "DBC" in mt:
        return ("SST", False)

    # 4. VIP
    if "BTC" in mt or "BP" in mt or "VIP" in mt:
        return ("VIP", False)

    # 5. Fallback
    return ("PV", True)


def bin_index(layer_g: LayerGroup, cell: CellClass) -> int:
    """Row-major: 4 layers × 4 classes → 0..15."""
    return LAYER_GROUPS.index(layer_g) * len(CELL_CLASSES) + CELL_CLASSES.index(cell)


def bin_label(bin_id: int) -> str:
    """Human-readable label for bin index 0..15 (same row-major as ``bin_index``)."""
    if not (0 <= bin_id < 16):
        raise ValueError(f"bin_id must be 0..15, got {bin_id}")
    lg = LAYER_GROUPS[bin_id // len(CELL_CLASSES)]
    cc = CELL_CLASSES[bin_id % len(CELL_CLASSES)]
    return f"{lg}_{cc}"


def ids_in_layers(pop, layers: tuple[str, ...] = ("2", "3", "4", "5", "6")) -> np.ndarray:
    parts = [pop.ids({"layer": ly}) for ly in layers]
    return np.unique(np.concatenate(parts)) if parts else np.array([], dtype=np.int64)


def sample_node_ids(
    pop, rng: np.random.Generator, n: int, layers: tuple[str, ...] = ("2", "3", "4", "5", "6")
) -> np.ndarray:
    """Sample n distinct node ids restricted to cortical layers 2–6."""
    pool = ids_in_layers(pop, layers)
    if len(pool) < n:
        raise RuntimeError(f"Need at least {n} nodes in layers {layers}, got {len(pool)}")
    pick = rng.choice(pool, size=n, replace=False)
    return np.sort(pick)


def ids_for_bin(pop, layer_g: LayerGroup, cell: CellClass) -> np.ndarray:
    """All node ids in S1nonbarrel_neurons matching layer group + cell class."""
    if layer_g == "L23":
        layer_ids = np.concatenate([pop.ids({"layer": "2"}), pop.ids({"layer": "3"})])
    else:
        m = {"L4": "4", "L5": "5", "L6": "6"}
        layer_ids = pop.ids({"layer": m[layer_g]})
    layer_ids = np.unique(layer_ids)
    if len(layer_ids) == 0:
        return layer_ids.astype(np.int64)
    df = pop.get(layer_ids, ["mtype", "synapse_class"])
    mts = df["mtype"].astype(str).to_numpy()
    scs = df["synapse_class"].astype(str).to_numpy()
    cells = np.array(
        [classify_mtype(m, s)[0] for m, s in zip(mts, scs, strict=False)], dtype=object
    )
    idx = df.index.to_numpy()
    return idx[cells == cell].astype(np.int64)


def sample_bin_nodes(
    pop,
    rng: np.random.Generator,
    layer_g: LayerGroup,
    cell: CellClass,
    n: int,
) -> np.ndarray:
    key = (id(pop), layer_g, cell)
    if key not in _BIN_POOL_CACHE:
        _BIN_POOL_CACHE[key] = ids_for_bin(pop, layer_g, cell)
    pool = _BIN_POOL_CACHE[key]
    if len(pool) < n:
        raise RuntimeError(f"Bin {layer_g}-{cell} has only {len(pool)} nodes; need {n}")
    return rng.choice(pool, size=n, replace=False)


def load_circuit(circuit_config: Path | None = None):
    import bluepysnap

    p = circuit_config if circuit_config is not None else CIRCUIT_CONFIG
    return bluepysnap.Circuit(str(p))
