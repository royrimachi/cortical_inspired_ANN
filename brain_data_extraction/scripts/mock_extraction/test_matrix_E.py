#!/usr/bin/env python3
"""Mock matrix E: recurrent edge population (same source and target node population)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import INTRA_POP, NODE_POP, load_circuit


def main() -> int:
    circuit = load_circuit()
    ep = circuit.edges[INTRA_POP]

    assert ep.source.name == NODE_POP, f"source pop {ep.source.name!r} != {NODE_POP!r}"
    assert ep.target.name == NODE_POP, f"target pop {ep.target.name!r} != {NODE_POP!r}"
    n = int(ep.size)
    assert n > 0, "intra-cortical recurrent edge population is empty"

    print(f"matrix_E OK: intra_edges={n} source==target=={NODE_POP!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
