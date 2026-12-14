"""Stream intra-cortical edges once; aggregate 16×16 pathways + HLL pair cardinality."""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from mock_extraction._common import (  # noqa: E402
    CIRCUIT_CONFIG,
    INTRA_POP,
    NODE_POP,
    bin_index,
    bin_label,
    classify_mtype,
    layer_group,
    load_circuit,
)

from .hll import DEFAULT_PRECISION, HyperLogLog, pack_pair

_EXTRACTION_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = _EXTRACTION_ROOT / "data" / "generated"

EDGE_POP_H5_GROUP = "S1nonbarrel_neurons__S1nonbarrel_neurons__chemical"
EDGE_PROP_GROUP = "0"

# Staged output names (allowlisted for tmp cleanup only).
_FINAL_MATRIX_CSV = (
    "matrix_A_cardinality.csv",
    "matrix_B_probability.csv",
    "matrix_C_strength.csv",
    "matrix_D_spatial.csv",
    "matrix_E_recurrence.csv",
)
_FINAL_MASTER = "biological_blueprint.csv"
_FINAL_COVERAGE = "extraction_coverage.json"


def _tmp_name(final: str) -> str:
    return f"{final}.tmp"


def _allowlisted_tmp_paths(output_dir: Path) -> list[Path]:
    names = [*_FINAL_MATRIX_CSV, _FINAL_MASTER, _FINAL_COVERAGE]
    return [output_dir / _tmp_name(n) for n in names]


def _cleanup_allowlisted_tmp(output_dir: Path) -> None:
    """Remove stale *.tmp from a prior killed publish (allowlist only)."""
    for p in _allowlisted_tmp_paths(output_dir):
        try:
            if p.is_file():
                p.unlink()
        except OSError:
            pass


def expected_edges_seen(ntot: int, edge_stride: int, max_edges: int | None) -> int:
    """How many edge rows are evaluated (after stride), capped by max_edges."""
    stride = max(1, edge_stride)
    eligible = (ntot + stride - 1) // stride
    if max_edges is not None:
        return min(max_edges, eligible)
    return eligible


@dataclass
class CoverageCounters:
    edges_seen: int = 0
    edges_counted: int = 0
    skipped_src_L1: int = 0
    skipped_tgt_L1: int = 0
    skipped_src_other: int = 0
    skipped_tgt_other: int = 0
    skipped_src_binned_tgt_L1: int = 0
    skipped_L1_src_any: int = 0

    def skipped_edges(self) -> int:
        return self.edges_seen - self.edges_counted


@dataclass
class PathwayStats:
    n_syn: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.uint64))
    sum_w: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.float64))
    sum_w2: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.float64))
    sum_d: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.float64))
    sum_d2: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.float64))
    hll: list[HyperLogLog] = field(
        default_factory=lambda: [HyperLogLog(DEFAULT_PRECISION) for _ in range(256)]
    )

    def total_synapses(self) -> int:
        return int(self.n_syn.sum())


def expand_paths(cfg: dict, base_dir: Path) -> dict:
    manifest = cfg.get("manifest", {})
    repl = {k: str(base_dir) for k, v in manifest.items() if k.startswith("$")}
    out = json.dumps(cfg)

    def sub(s: str) -> str:
        for token, path in repl.items():
            s = s.replace(token, path)
        return s

    return json.loads(sub(out))


def resolve_intra_edges_h5() -> Path:
    base = CIRCUIT_CONFIG.parent
    with CIRCUIT_CONFIG.open() as fp:
        cfg = json.load(fp)
    cfg_e = expand_paths(cfg, base)
    for block in cfg_e["networks"]["edges"]:
        pops = block.get("populations", {})
        if INTRA_POP in pops:
            return Path(block["edges_file"])
    raise FileNotFoundError(f"No edges file for {INTRA_POP} in circuit config")


def build_node_tables(
    pop,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (node_bin int8, layer_digit int8, x,y,z float64 per node id, n_per_bin int64 length 16)."""
    n = int(pop.size)
    node_bin = np.full(n, -1, dtype=np.int8)
    layer_digit = np.zeros(n, dtype=np.int8)
    pos = pop.get(np.arange(n, dtype=np.int64), ["layer", "mtype", "synapse_class", "x", "y", "z"])
    x = np.zeros(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    for nid in range(n):
        row = pos.loc[int(nid)]
        x[nid] = float(row["x"])
        y[nid] = float(row["y"])
        z[nid] = float(row["z"])
        lyr = str(row["layer"]).strip()
        if lyr == "1":
            layer_digit[nid] = 1
            continue
        lg = layer_group(lyr)
        if lg is None:
            layer_digit[nid] = 0
            continue
        layer_digit[nid] = int(lyr) if lyr.isdigit() else 0
        cell, _ = classify_mtype(str(row["mtype"]), str(row["synapse_class"]))
        node_bin[nid] = bin_index(lg, cell)
    valid = node_bin >= 0
    n_per_bin = np.bincount(node_bin[valid].astype(np.int64), minlength=16).astype(np.int64)
    return node_bin, layer_digit, x, y, z, n_per_bin


def _update_skip(
    cov: CoverageCounters, s: int, t: int, node_bin: np.ndarray, layer_digit: np.ndarray
) -> None:
    bs, bt = int(node_bin[s]), int(node_bin[t])
    ls, lt = int(layer_digit[s]), int(layer_digit[t])
    if ls == 1:
        cov.skipped_L1_src_any += 1
        cov.skipped_src_L1 += 1
    elif bs < 0:
        cov.skipped_src_other += 1
    if lt == 1:
        cov.skipped_tgt_L1 += 1
        if bs >= 0:
            cov.skipped_src_binned_tgt_L1 += 1
    elif bt < 0:
        cov.skipped_tgt_other += 1


def run_extraction(
    output_dir: Path | None = None,
    max_edges: int | None = None,
    edge_stride: int = 1,
    chunk_rows: int = 1_000_000,
) -> dict[str, Any]:
    output_dir = output_dir or DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    circuit = load_circuit()
    pop = circuit.nodes[NODE_POP]
    node_bin, layer_digit, x, y, z, n_per_bin = build_node_tables(pop)

    h5_path = resolve_intra_edges_h5()
    cov = CoverageCounters()
    st = PathwayStats()

    with h5py.File(h5_path, "r") as h5:
        grp = h5["edges"][EDGE_POP_H5_GROUP]
        d_src = grp["source_node_id"]
        d_tgt = grp["target_node_id"]
        d_cond = grp[EDGE_PROP_GROUP]["conductance"]
        ntot = int(d_src.shape[0])
        start = 0
        while start < ntot:
            if max_edges is not None and cov.edges_seen >= max_edges:
                break
            end = min(ntot, start + chunk_rows)
            src = np.asarray(d_src[start:end], dtype=np.uint64)
            tgt = np.asarray(d_tgt[start:end], dtype=np.uint64)
            cond = np.asarray(d_cond[start:end], dtype=np.float32)
            lim = len(src)
            for i in range(lim):
                if max_edges is not None and cov.edges_seen >= max_edges:
                    break
                gi = start + i
                if edge_stride > 1 and (gi % edge_stride != 0):
                    continue
                s = int(src[i])
                t = int(tgt[i])
                cov.edges_seen += 1
                bs = int(node_bin[s])
                bt = int(node_bin[t])
                if bs < 0 or bt < 0:
                    _update_skip(cov, s, t, node_bin, layer_digit)
                    continue
                pid = bs * 16 + bt
                cov.edges_counted += 1
                st.n_syn[pid] += 1
                w = float(cond[i])
                st.sum_w[pid] += w
                st.sum_w2[pid] += w * w
                dx = x[s] - x[t]
                dy = y[s] - y[t]
                dz = z[s] - z[t]
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                st.sum_d[pid] += d
                st.sum_d2[pid] += d * d
                st.hll[pid].add_packed_pair(pack_pair(s, t))
            start = end

    assert cov.edges_seen == cov.edges_counted + cov.skipped_edges(), (
        f"coverage invariant: seen={cov.edges_seen} counted={cov.edges_counted} "
        f"skipped={cov.skipped_edges()}"
    )
    exp_seen = expected_edges_seen(ntot, edge_stride, max_edges)
    assert cov.edges_seen == exp_seen, (
        f"edges_seen {cov.edges_seen} != expected {exp_seen} "
        f"(ntot={ntot}, stride={edge_stride}, max_edges={max_edges})"
    )

    total_syn = st.total_synapses()
    rows = _build_pathway_rows(st, n_per_bin, total_syn)

    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "circuit_config": str(CIRCUIT_CONFIG),
        "edges_h5": str(h5_path),
        "total_edge_rows_in_file": ntot,
        "expected_edges_seen": exp_seen,
        "max_edges": max_edges,
        "edge_stride": edge_stride,
        "chunk_rows": chunk_rows,
        **asdict(cov),
        **HyperLogLog(DEFAULT_PRECISION).merge_metadata(),
        "run_status": "complete",
    }
    _publish_outputs_atomic(output_dir, rows, meta)
    return meta


def _publish_outputs_atomic(
    output_dir: Path, rows: list[dict[str, Any]], meta: dict[str, Any]
) -> None:
    """Write all artifacts as *.tmp, then os.replace to final names; JSON last.

    ``os.replace`` is atomic per file on POSIX; the bundle of CSVs + JSON is not one
    filesystem transaction. ``extraction_coverage.json`` is replaced last so
    ``run_status`` implies CSVs and blueprint finished.
    """
    import csv

    _cleanup_allowlisted_tmp(output_dir)

    fieldnames = list(rows[0].keys()) if rows else []
    matrix_specs: list[tuple[str, list[str]]] = [
        (
            "matrix_A_cardinality.csv",
            [
                "src_bin",
                "tgt_bin",
                "src_label",
                "tgt_label",
                "n_src",
                "n_tgt",
                "n_synapses",
                "rho_synapses_per_pair",
            ],
        ),
        (
            "matrix_B_probability.csv",
            [
                "src_bin",
                "tgt_bin",
                "src_label",
                "tgt_label",
                "n_src",
                "n_tgt",
                "P_density",
                "P_occupancy_hat",
                "cardinality_method",
                "multiplicity_is_estimate",
                "n_unique_pairs_hll",
                "avg_multiplicity_hat",
            ],
        ),
        (
            "matrix_C_strength.csv",
            [
                "src_bin",
                "tgt_bin",
                "src_label",
                "tgt_label",
                "n_synapses",
                "mu_weight",
                "sigma_weight",
            ],
        ),
        (
            "matrix_D_spatial.csv",
            ["src_bin", "tgt_bin", "src_label", "tgt_label", "n_synapses", "mu_dist", "sigma_dist"],
        ),
        (
            "matrix_E_recurrence.csv",
            [
                "src_bin",
                "tgt_bin",
                "src_label",
                "tgt_label",
                "n_synapses",
                "within_same_bin",
                "diag_fraction",
            ],
        ),
    ]

    def write_csv(path: Path, cols: list[str]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in cols})

    publish_ok = False
    try:
        for final, cols in matrix_specs:
            tmp = output_dir / _tmp_name(final)
            write_csv(tmp, cols)

        tmp_master = output_dir / _tmp_name(_FINAL_MASTER)
        with tmp_master.open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

        tmp_cov = output_dir / _tmp_name(_FINAL_COVERAGE)
        tmp_cov.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        for final, _cols in matrix_specs:
            os.replace(output_dir / _tmp_name(final), output_dir / final)
        os.replace(tmp_master, output_dir / _FINAL_MASTER)
        os.replace(tmp_cov, output_dir / _FINAL_COVERAGE)

        publish_ok = True
    finally:
        if not publish_ok:
            _cleanup_allowlisted_tmp(output_dir)

    print("=== extraction coverage ===", file=sys.stderr)
    print(json.dumps(meta, indent=2, default=str), file=sys.stderr)
    print(f"published under {output_dir}", file=sys.stderr)


def _build_pathway_rows(
    st: PathwayStats,
    n_per_bin: np.ndarray,
    total_syn: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for src_bin in range(16):
        for tgt_bin in range(16):
            pid = src_bin * 16 + tgt_bin
            ns = int(st.n_syn[pid])
            n_src = int(n_per_bin[src_bin])
            n_tgt = int(n_per_bin[tgt_bin])
            denom = max(1, n_src * n_tgt)
            p_density = ns / denom
            if ns == 0:
                n_unique_hll = 0.0
                p_occ = 0.0
                avg_mult = ""
                mu_w = sigma_w = mu_d = sigma_d = ""
            else:
                n_unique_hll = float(st.hll[pid].cardinality())
                p_occ = min(1.0, n_unique_hll / denom) if denom > 0 else 0.0
                avg_mult = ns / max(1.0, n_unique_hll)
                mu_w = st.sum_w[pid] / ns
                mu2_w = st.sum_w2[pid] / ns
                var_w = max(0.0, mu2_w - mu_w * mu_w)
                sigma_w = math.sqrt(var_w)
                mu_d = st.sum_d[pid] / ns
                mu2_d = st.sum_d2[pid] / ns
                var_d = max(0.0, mu2_d - mu_d * mu_d)
                sigma_d = math.sqrt(var_d)
            rows.append(
                {
                    "src_bin": src_bin,
                    "tgt_bin": tgt_bin,
                    "src_label": bin_label(src_bin),
                    "tgt_label": bin_label(tgt_bin),
                    "n_src": n_src,
                    "n_tgt": n_tgt,
                    "n_synapses": ns,
                    "rho_synapses_per_pair": p_density,
                    "P_density": p_density,
                    "P_occupancy_hat": p_occ,
                    "n_unique_pairs_hll": n_unique_hll,
                    "avg_multiplicity_hat": avg_mult,
                    "cardinality_method": "hll",
                    "multiplicity_is_estimate": True,
                    "mu_weight": mu_w,
                    "sigma_weight": sigma_w,
                    "mu_dist": mu_d,
                    "sigma_dist": sigma_d,
                    "within_same_bin": src_bin == tgt_bin,
                    "diag_fraction": (ns / total_syn) if total_syn > 0 else 0.0,
                }
            )
    return rows
