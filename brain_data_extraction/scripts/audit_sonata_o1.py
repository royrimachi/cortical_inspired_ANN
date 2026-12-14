#!/usr/bin/env python3
"""Read-only SONATA audit for O1_data circuit_config.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
CFG_PATH = BASE.parent / "data" / "external" / "11113043" / "O1_data" / "circuit_config.json"


def expand_paths(cfg: dict, base_dir: Path) -> dict:
    manifest = cfg.get("manifest", {})
    repl = {k: str(base_dir) for k, v in manifest.items() if k.startswith("$")}
    out = json.dumps(cfg)

    def sub(s: str) -> str:
        for token, path in repl.items():
            s = s.replace(token, path)
        return s

    return json.loads(sub(out))


def h5_sanity(path: Path) -> dict:
    import h5py

    info: dict = {"path": str(path), "ok": False, "root_keys": [], "error": None}
    if not path.is_file():
        info["error"] = "missing"
        return info
    try:
        with h5py.File(path, "r") as f:
            info["root_keys"] = list(f.keys())
        info["ok"] = True
    except Exception as e:  # noqa: BLE001
        info["error"] = repr(e)
    return info


def main() -> int:
    if not CFG_PATH.is_file():
        print(f"ERROR: circuit_config not found: {CFG_PATH}", file=sys.stderr)
        return 1

    scripts = Path(__file__).resolve().parent
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))

    base_dir = CFG_PATH.parent
    with CFG_PATH.open() as fp:
        cfg = json.load(fp)
    cfg_resolved = expand_paths(cfg, base_dir)

    print("=== HDF5 integrity (h5py) ===")
    h5_files: list[Path] = []
    for net in cfg_resolved.get("networks", {}).get("nodes", []):
        h5_files.append(Path(net["nodes_file"]))
    for net in cfg_resolved.get("networks", {}).get("edges", []):
        h5_files.append(Path(net["edges_file"]))

    all_ok = True
    for p in h5_files:
        r = h5_sanity(p)
        status = "OK" if r["ok"] else f"FAIL: {r.get('error')}"
        print(f"  {status}  {p}")
        if r["ok"]:
            print(f"       root: {r['root_keys'][:20]}{'...' if len(r['root_keys']) > 20 else ''}")
        all_ok = all_ok and r["ok"]

    print("\n=== libsonata / bluepysnap circuit load ===")
    import bluepysnap
    import libsonata

    cc = libsonata.CircuitConfig.from_file(str(CFG_PATH))
    print(
        f"  libsonata CircuitConfig: OK  node_pops={cc.node_populations} edge_pops={cc.edge_populations}"
    )

    circuit = bluepysnap.Circuit(str(CFG_PATH))
    print("\n=== Node population sizes ===")
    node_sizes = {}
    for name in circuit.nodes:
        n = circuit.nodes[name]
        node_sizes[name] = int(n.size)
        print(f"  {name}: {n.size}")

    print("\n=== Edge population sizes (synapse rows) ===")
    edge_sizes = {}
    total_syn = 0
    for name in circuit.edges:
        e = circuit.edges[name]
        edge_sizes[name] = int(e.size)
        total_syn += int(e.size)
        print(f"  {name}: {e.size}")
    print(f"  TOTAL edges (all populations): {total_syn}")

    cortical = node_sizes.get("S1nonbarrel_neurons", 0)
    print("\n=== Expectation check (~211k cortical in S1nonbarrel_neurons) ===")
    print(f"  S1nonbarrel_neurons count: {cortical}")
    if 200_000 <= cortical <= 230_000:
        print("  Within typical ~211k band.")
    else:
        print("  WARNING: count outside 200k–230k band.")

    print("\n=== Node property names (S1nonbarrel_neurons) ===")
    pop = circuit.nodes["S1nonbarrel_neurons"]
    props = sorted(pop.property_names)
    print(f"  count={len(props)}")
    print("  " + ", ".join(props[:40]))
    if len(props) > 40:
        print("  ...")

    _mem_kw = ("tau", "cm", "pas", "model", "template", "emodel", "morph", "conduct", "capac")
    mem_props = [p for p in props if any(k in p.lower() for k in _mem_kw)]
    print("\n=== Membrane / model-related node properties (name filter) ===")
    if not mem_props:
        print("  (none matched filter)")
    else:
        print(f"  count={len(mem_props)}")
        print("  " + ", ".join(mem_props))

    _model_cols = [
        p for p in props if p in ("model_template", "model_type", "parsed_model_template")
    ]
    if _model_cols:
        col = _model_cols[0]
        print(f"\n=== Sample unique {col} (up to 12, cortical layers 2–6) ===")
        try:
            import numpy as np
            from mock_extraction._common import sample_node_ids  # noqa: E402

            rng = np.random.default_rng(0)
            sid = sample_node_ids(pop, rng, min(5000, int(pop.size)))
            vals = sorted(set(pop.get(sid, col).astype(str).to_numpy().tolist()))
            for v in vals[:12]:
                print(f"    {v}")
            if len(vals) > 12:
                print(f"    ... ({len(vals)} unique)")
        except Exception as e:  # noqa: BLE001
            print(f"  (sample failed: {e!r})")

    print("\n=== Edge property names (first chemical intra) ===")
    intra = "S1nonbarrel_neurons__S1nonbarrel_neurons__chemical"
    if intra in circuit.edges:
        ep = circuit.edges[intra]
        eprops = sorted(ep.property_names)
        print(f"  {intra}: {len(eprops)} properties")
        print("  " + ", ".join(eprops))

    print("\n=== Hello world: unique mtype in layer 4 (property layer=='4') ===")
    # node_sets.json uses per-mtype keys (e.g. L4_SBC); there is no single "L4" set.
    l4_ids = pop.ids({"layer": "4"})  # layer is categorical string in this circuit
    mtypes = sorted(set(pop.get(l4_ids, "mtype")))
    print(f"  L4 node count: {len(l4_ids)}")
    print(f"  unique mtype ({len(mtypes)}): {mtypes}")

    print("\n=== Environment ===")
    try:
        import torch

        print(f"  torch {torch.__version__}  cuda_available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  cuda device: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("  torch: NOT INSTALLED (install before ANN training; see data_schema_report.md)")

    print(f"  bluepysnap {getattr(bluepysnap, '__version__', '?')}")
    try:
        from importlib.metadata import version as pkg_version

        print(f"  libsonata {pkg_version('libsonata')}")
    except Exception:  # noqa: BLE001
        print("  libsonata (version from package metadata unavailable)")

    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
