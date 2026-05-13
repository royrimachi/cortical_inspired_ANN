#!/usr/bin/env python3
"""Mock matrix C: conductance statistics on L4-PC → L23-PC pathway (same sample as B)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from bluepysnap.sonata_constants import Edge

from _common import INTRA_POP, RNG_SEED, load_circuit, sample_bin_nodes


def main() -> int:
    rng = np.random.default_rng(RNG_SEED)
    circuit = load_circuit()
    pop = circuit.nodes["S1nonbarrel_neurons"]
    edges = circuit.edges[INTRA_POP]

    src = sample_bin_nodes(pop, rng, "L4", "PC", 100)
    tgt = sample_bin_nodes(pop, rng, "L23", "PC", 100)

    g = edges.pathway_edges(
        source=src,
        target=tgt,
        properties=["conductance"],
    )
    if len(g) == 0:
        raise AssertionError("no edges in pathway; cannot verify conductance")

    vals = g["conductance"].to_numpy(dtype=float)
    assert np.all(np.isfinite(vals)), "non-finite conductance"
    assert np.all(vals > 0), f"conductance must be positive (nS); min={vals.min()}"
    mean_g, std_g = float(vals.mean()), float(vals.std(ddof=0))
    print(f"matrix_C OK: n={len(vals)} mean_conductance={mean_g:.6g} std={std_g:.6g} (nS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
