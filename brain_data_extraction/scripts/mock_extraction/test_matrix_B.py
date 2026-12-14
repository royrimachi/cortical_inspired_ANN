#!/usr/bin/env python3
"""Mock matrix B: connection occupancy between two bins (L4-PC → L23-PC).

P is defined as the fraction of directed source–target pairs (100×100) that
have at least one synapse, so 0 <= P <= 1 even when multiple synapses per pair.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from _common import INTRA_POP, RNG_SEED, load_circuit, sample_bin_nodes
from bluepysnap.sonata_constants import Edge


def main() -> int:
    rng = np.random.default_rng(RNG_SEED)
    circuit = load_circuit()
    pop = circuit.nodes["S1nonbarrel_neurons"]
    edges = circuit.edges[INTRA_POP]

    src = sample_bin_nodes(pop, rng, "L4", "PC", 100)
    tgt = sample_bin_nodes(pop, rng, "L23", "PC", 100)

    df = edges.pathway_edges(
        source=src,
        target=tgt,
        properties=[Edge.SOURCE_NODE_ID, Edge.TARGET_NODE_ID],
    )
    if len(df) == 0:
        pairs: set[tuple[int, int]] = set()
    else:
        pairs = set(
            zip(
                df[Edge.SOURCE_NODE_ID].astype(int),
                df[Edge.TARGET_NODE_ID].astype(int),
                strict=False,
            )
        )

    denom = 100 * 100
    p = len(pairs) / denom
    assert 0.0 <= p <= 1.0, f"occupancy P={p} out of range"
    print(f"matrix_B OK: occupied_pairs={len(pairs)} P_occupancy={p:.6f} (denom={denom})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
