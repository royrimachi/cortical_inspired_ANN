#!/usr/bin/env python3
"""Mock matrix D: soma Euclidean distances for connected pairs (microns)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from _common import INTRA_POP, NODE_POP, RNG_SEED, load_circuit, sample_bin_nodes
from bluepysnap.sonata_constants import Edge

# Cortical extent safety bound (µm); SONATA coords for this circuit are in micrometers.
MAX_DISTANCE_UM = 5000.0


def main() -> int:
    rng = np.random.default_rng(RNG_SEED)
    circuit = load_circuit()
    pop = circuit.nodes[NODE_POP]
    edges = circuit.edges[INTRA_POP]

    src = sample_bin_nodes(pop, rng, "L4", "PC", 100)
    tgt = sample_bin_nodes(pop, rng, "L23", "PC", 100)

    df = edges.pathway_edges(
        source=src,
        target=tgt,
        properties=[Edge.SOURCE_NODE_ID, Edge.TARGET_NODE_ID],
    )
    if len(df) == 0:
        raise AssertionError("no edges for distance test")

    take = df.iloc[: min(100, len(df))]
    pre_ids = take[Edge.SOURCE_NODE_ID].astype(int).to_numpy()
    post_ids = take[Edge.TARGET_NODE_ID].astype(int).to_numpy()
    uniq = np.unique(np.concatenate([pre_ids, post_ids]))
    pos = pop.get(uniq, ["x", "y", "z"])
    coord = {
        int(i): (float(pos.loc[i, "x"]), float(pos.loc[i, "y"]), float(pos.loc[i, "z"]))
        for i in uniq
    }

    dists = []
    for a, b in zip(pre_ids, post_ids, strict=False):
        xa, ya, za = coord[int(a)]
        xb, yb, zb = coord[int(b)]
        d = np.sqrt((xa - xb) ** 2 + (ya - yb) ** 2 + (za - zb) ** 2)
        dists.append(d)

    dists_arr = np.array(dists, dtype=float)
    assert np.all(np.isfinite(dists_arr))
    assert np.all(dists_arr >= 0)
    assert np.all(dists_arr <= MAX_DISTANCE_UM), (
        f"max distance {dists_arr.max()} > {MAX_DISTANCE_UM} µm"
    )
    print(
        f"matrix_D OK: n_pairs={len(dists_arr)} d_min={dists_arr.min():.3f} "
        f"d_max={dists_arr.max():.3f} µm"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
