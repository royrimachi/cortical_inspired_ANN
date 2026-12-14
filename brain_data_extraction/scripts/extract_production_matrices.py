#!/usr/bin/env python3
"""CLI: stream O1 intra-cortical edges and write biological_blueprint CSVs (HLL multiplicity).

Multiplicity and P_occupancy_hat use HyperLogLog (see extraction_coverage.json for precision).
Outputs are written as *.tmp then renamed atomically per file; extraction_coverage.json is
updated last with run_status=complete when the full publish succeeds.
Use --max-edges for smoke tests; full scan is the default and can take hours.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from sonata_extraction.extraction import DEFAULT_OUTPUT_DIR, run_extraction  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for CSVs and extraction_coverage.json (default: {DEFAULT_OUTPUT_DIR})",
    )
    p.add_argument(
        "--max-edges",
        type=int,
        default=None,
        help="Stop after processing this many edges (after stride filter). Default: full file.",
    )
    p.add_argument(
        "--edge-stride",
        type=int,
        default=1,
        help="Process every K-th edge by global index (deterministic subsample). Default: 1 (all).",
    )
    p.add_argument(
        "--chunk-rows",
        type=int,
        default=1_000_000,
        help="HDF5 read chunk size (default: 1_000_000).",
    )
    args = p.parse_args()
    if args.edge_stride < 1:
        print("edge-stride must be >= 1", file=sys.stderr)
        return 2
    run_extraction(
        output_dir=args.output_dir,
        max_edges=args.max_edges,
        edge_stride=args.edge_stride,
        chunk_rows=args.chunk_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
