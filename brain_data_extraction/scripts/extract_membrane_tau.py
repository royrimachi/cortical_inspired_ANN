#!/usr/bin/env python3
"""Extract membrane τ proxy (ms) per cell class from O1 SONATA + e-models (bbp_env / brain_extract).

Tier 1a: if a SONATA node column stores τ in ms, use median per class (PC/PV/SST/VIP).
Tier 1b: else parse each cell's ``model_template`` HOC under ``emodels_hoc/`` for somatic ``cm``
        and global ``g_pas``; τ_ms ≈ cm / g_pas * 1e-3 (see ``membrane_tau_lib``).
Tier 2:   missing classes fall back to literature defaults (same as legacy nn_model CLI).

Run from ``PartI`` (or anywhere) with ``brain_extract`` / ``bbp_env``::

    conda activate brain_extract
    python brain_data_extraction/scripts/extract_membrane_tau.py --help
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from membrane_tau_lib import (  # noqa: E402
    CELL_CLASSES,
    LITERATURE_TAU_MS,
    SourceKind,
    membrane_related_property_names,
    parse_hoc_somatic_cm_and_all_g_pas,
    pick_model_column,
    pick_tau_sonata_column,
    strip_hoc_template_prefix,
    tau_ms_hoc_soma_proxy,
    validate_tau_ms_json,
    write_tau_json,
)
from mock_extraction._common import (  # noqa: E402
    CIRCUIT_CONFIG,
    CellClass,
    ids_for_bin,
    load_circuit,
)

_EXTRACTION_ROOT = Path(__file__).resolve().parents[1]


def _ids_for_cell_class(pop, cell: CellClass) -> np.ndarray:
    parts: list[np.ndarray] = []
    for lg in ("L23", "L4", "L5", "L6"):
        parts.append(ids_for_bin(pop, lg, cell))
    if not parts:
        return np.array([], dtype=np.int64)
    return np.unique(np.concatenate(parts))


def _sample_ids(ids: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    if len(ids) == 0:
        return ids.astype(np.int64)
    n = min(int(n), len(ids))
    return np.sort(rng.choice(ids, size=n, replace=False))


def _try_sonata_tau_column(
    pop,
    tau_col: str,
    sample_per_class: int,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {k: [] for k in CELL_CLASSES}
    for cell in CELL_CLASSES:
        ids = _ids_for_cell_class(pop, cell)  # type: ignore[arg-type]
        sid = _sample_ids(ids, rng, sample_per_class)
        if len(sid) == 0:
            continue
        col = pop.get(sid, [tau_col])[tau_col].to_numpy()
        for x in col:
            try:
                v = float(x)
            except (TypeError, ValueError):
                continue
            if np.isfinite(v) and v > 0.0:
                out[cell].append(v)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--circuit-config",
        type=Path,
        default=CIRCUIT_CONFIG,
        help="SONATA circuit_config.json (default: O1 under data/external/...)",
    )
    p.add_argument(
        "--emodels-dir",
        type=Path,
        default=None,
        help="Directory of *.hoc e-models (default: <circuit_dir>/emodels_hoc)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=_EXTRACTION_ROOT / "data" / "generated" / "membrane_tau_ms.json",
        help="Output JSON path",
    )
    p.add_argument("--sample-per-class", type=int, default=800, help="Max nodes sampled per cell class")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for subsampling")
    args = p.parse_args()

    cfg_path: Path = args.circuit_config.expanduser().resolve()
    if not cfg_path.is_file():
        print(f"ERROR: circuit_config not found: {cfg_path}", file=sys.stderr)
        return 1

    emodels_dir: Path
    if args.emodels_dir is not None:
        emodels_dir = args.emodels_dir.expanduser().resolve()
    else:
        emodels_dir = cfg_path.parent / "emodels_hoc"

    circuit = load_circuit(cfg_path)
    pop = circuit.nodes["S1nonbarrel_neurons"]
    props = sorted(pop.property_names)

    tau_col = pick_tau_sonata_column(props)
    model_col = pick_model_column(props)

    print("=== Membrane τ extraction ===", file=sys.stderr)
    print(f"circuit_config={cfg_path}", file=sys.stderr)
    print(f"emodels_dir={emodels_dir}", file=sys.stderr)
    print(f"candidate tau column: {tau_col!r}", file=sys.stderr)
    print(f"model column: {model_col!r}", file=sys.stderr)
    print(f"membrane-related properties: {membrane_related_property_names(props)}", file=sys.stderr)

    rng = np.random.default_rng(int(args.seed))
    detail: dict[str, object] = {
        "per_class": {},
        "sonata_tau_column": tau_col,
        "model_column": model_col,
    }

    sonata_lists: dict[str, list[float]] | None = None
    if tau_col is not None:
        try:
            sonata_lists = _try_sonata_tau_column(
                pop,
                tau_col,
                int(args.sample_per_class),
                rng,
            )
            for cell in CELL_CLASSES:
                ids = _ids_for_cell_class(pop, cell)  # type: ignore[arg-type]
                sid = _sample_ids(ids, rng, int(args.sample_per_class))
                detail["per_class"][cell] = {
                    "n_pool": int(len(ids)),
                    "n_sampled": int(len(sid)),
                    "n_finite_tau": int(len(sonata_lists[cell])),
                }
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: SONATA tau column read failed ({e!r})", file=sys.stderr)
            sonata_lists = None

    sonata_ok = (
        sonata_lists is not None
        and all(len(sonata_lists[c]) > 0 for c in CELL_CLASSES)
    )

    if sonata_ok:
        assert sonata_lists is not None
        used_lit: list[str] = []
        tau_ms_out: dict[str, float] = {}
        for cell in CELL_CLASSES:
            xs = sonata_lists[cell]
            tau_ms_out[cell] = float(np.median(np.asarray(xs, dtype=np.float64)))
        src: SourceKind = "sonata_property"
        write_tau_json(
            args.output,
            tau_ms=tau_ms_out,
            source=src,
            circuit_config=cfg_path,
            extra={"detail": detail, "literature_fallback_classes": used_lit},
        )
        print(f"wrote {args.output} source={src}", file=sys.stderr)
        validate_tau_ms_json(json.loads(args.output.read_text(encoding="utf-8")))
        return 0

    if model_col is None or not emodels_dir.is_dir():
        print(
            "WARNING: HOC proxy unavailable (no model column or emodels_dir); using literature defaults.",
            file=sys.stderr,
        )
        write_tau_json(
            args.output,
            tau_ms=dict(LITERATURE_TAU_MS),
            source="literature_fallback",
            circuit_config=cfg_path,
            extra={
                "detail": detail,
                "warnings": ["no_usable_sonata_tau_and_no_hoc_path"],
            },
        )
        print(f"wrote {args.output} source=literature_fallback", file=sys.stderr)
        validate_tau_ms_json(json.loads(args.output.read_text(encoding="utf-8")))
        return 0

    # Tier 1b: HOC soma proxy
    tau_values: dict[str, list[float]] = {k: [] for k in CELL_CLASSES}
    hoc_cache: dict[str, tuple[float | None, float | None, str | None]] = {}
    for cell in CELL_CLASSES:
        ids = _ids_for_cell_class(pop, cell)  # type: ignore[arg-type]
        sid = _sample_ids(ids, rng, int(args.sample_per_class))
        n_ok = 0
        n_fail = 0
        for nid in sid:
            df = pop.get(np.asarray([int(nid)], dtype=np.int64), [model_col])
            tpl_raw = str(df.iloc[0][model_col])
            tpl = strip_hoc_template_prefix(tpl_raw)
            if tpl not in hoc_cache:
                hoc_path = emodels_dir / f"{tpl}.hoc"
                err: str | None = None
                cm_g: tuple[float | None, float | None] = (None, None)
                if hoc_path.is_file():
                    try:
                        text = hoc_path.read_text(encoding="utf-8", errors="replace")
                        cm_g = parse_hoc_somatic_cm_and_all_g_pas(text)
                    except OSError as e:
                        err = repr(e)
                else:
                    err = f"missing_file:{hoc_path.name}"
                hoc_cache[tpl] = (*cm_g, err)
            cm, g_pas, err = hoc_cache[tpl]
            if cm is not None and g_pas is not None and err is None:
                try:
                    tau_values[cell].append(tau_ms_hoc_soma_proxy(cm, g_pas))
                    n_ok += 1
                except ValueError:
                    n_fail += 1
            else:
                n_fail += 1
        detail["per_class"][cell] = {
            "n_pool": int(len(ids)),
            "n_sampled": int(len(sid)),
            "n_tau_ok": int(n_ok),
            "n_parse_or_file_fail": int(n_fail),
        }

    tau_ms_out2: dict[str, float] = {}
    used_lit2: list[str] = []
    for cell in CELL_CLASSES:
        xs = tau_values[cell]
        if xs:
            tau_ms_out2[cell] = float(np.median(np.asarray(xs, dtype=np.float64)))
        else:
            tau_ms_out2[cell] = float(LITERATURE_TAU_MS[cell])
            used_lit2.append(cell)

    if used_lit2 and any(len(tau_values[c]) > 0 for c in CELL_CLASSES):
        src2: SourceKind = "mixed"
    elif used_lit2:
        src2 = "literature_fallback"
    else:
        src2 = "hoc_soma_proxy"

    write_tau_json(
        args.output,
        tau_ms=tau_ms_out2,
        source=src2,
        circuit_config=cfg_path,
        extra={"detail": detail, "literature_fallback_classes": used_lit2},
    )
    print(f"wrote {args.output} source={src2}", file=sys.stderr)
    validate_tau_ms_json(json.loads(args.output.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    if os.environ.get("RUN_O1_TAU_EXTRACT", "1") == "0":
        print("SKIP: RUN_O1_TAU_EXTRACT=0", file=sys.stderr)
        raise SystemExit(0)
    raise SystemExit(main())
