#!/usr/bin/env python3
"""Mock matrix A: cardinality — 16-bin histogram over 1000 sampled nodes."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from _common import (
    RNG_SEED,
    bin_index,
    classify_mtype,
    layer_group,
    load_circuit,
    sample_node_ids,
)


def main() -> int:
    rng = np.random.default_rng(RNG_SEED)
    circuit = load_circuit()
    pop = circuit.nodes["S1nonbarrel_neurons"]

    ids = sample_node_ids(pop, rng, 1000)
    df = pop.get(ids, ["layer", "mtype", "synapse_class"])

    counts = np.zeros(16, dtype=np.int64)
    warned: set[tuple[str, str]] = set()

    for nid in ids:
        row = df.loc[int(nid)]
        lg = layer_group(row["layer"])
        if lg is None:
            raise AssertionError(f"sampled node {nid} has layer outside L2–L6: {row['layer']!r}")
        cell, fb = classify_mtype(str(row["mtype"]), str(row["synapse_class"]))
        if fb:
            key = (str(row["mtype"]), str(row["synapse_class"]))
            if key not in warned:
                warned.add(key)
                print(
                    f"[mock_matrix_A] WARNING: inhibitory fallback to PV for mtype={key[0]!r} "
                    f"synapse_class={key[1]!r}",
                    file=sys.stderr,
                )
        counts[bin_index(lg, cell)] += 1

    assert counts.sum() == 1000, f"bin sum {counts.sum()} != 1000"
    assert (counts >= 0).all()
    print(f"matrix_A OK: histogram sum={counts.sum()} bins={counts.tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
