"""Shared helpers for membrane time-constant proxy extraction (no PyTorch).

Used by ``extract_membrane_tau.py`` and unit tests. Parses BBP-style HOC
``biophys()`` blocks for somatic ``cm`` and global ``g_pas`` (``forsec CellRef.all``).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = 1

# Matches nn_model Phase-3 CLI defaults when circuit data is unavailable.
LITERATURE_TAU_MS: dict[str, float] = {"PC": 20.0, "PV": 10.0, "SST": 15.0, "VIP": 15.0}

CELL_CLASSES: tuple[str, ...] = ("PC", "PV", "SST", "VIP")

SourceKind = Literal["sonata_property", "hoc_soma_proxy", "literature_fallback", "mixed"]


def membrane_related_property_names(property_names: list[str]) -> list[str]:
    keys = ("tau", "cm", "pas", "model", "template", "emodel", "morph", "conduct", "capac")
    out = [p for p in sorted(property_names) if any(k in p.lower() for k in keys)]
    return out


def pick_tau_sonata_column(property_names: list[str]) -> str | None:
    """Return a SONATA column name if one plausibly stores τ_m in ms, else None."""
    ps = set(property_names)
    for cand in ("tau_m", "Tau_m", "TAU_M", "membrane_time_constant_ms"):
        if cand in ps:
            return cand
    taus = [p for p in property_names if "tau" in p.lower() and "syn" not in p.lower()]
    return taus[0] if len(taus) == 1 else None


def pick_model_column(property_names: list[str]) -> str | None:
    for c in ("model_template", "model_type", "parsed_model_template"):
        if c in property_names:
            return c
    return None


def strip_hoc_template_prefix(s: str) -> str:
    s = str(s).strip()
    if s.lower().startswith("hoc:"):
        return s[4:].strip()
    return s


def parse_hoc_somatic_cm_and_all_g_pas(hoc_text: str) -> tuple[float | None, float | None]:
    """Parse ``cm`` from ``forsec CellRef.somatic`` and ``g_pas`` from ``forsec CellRef.all``.

    Returns (cm_uF_per_cm2, g_pas_S_per_cm2) or (None, None) if not found.
    """
    # Non-greedy inner blocks: BBP templates do not nest braces inside these forsec blocks.
    m_all = re.search(
        r"forsec\s+CellRef\.all\s*\{([^}]*)\}",
        hoc_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    m_soma = re.search(
        r"forsec\s+CellRef\.somatic\s*\{([^}]*)\}",
        hoc_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    g_pas: float | None = None
    cm: float | None = None
    if m_all:
        mg = re.search(r"\bg_pas\s*=\s*([0-9eE.+-]+)", m_all.group(1), flags=re.IGNORECASE)
        if mg:
            g_pas = float(mg.group(1))
    if m_soma:
        mc = re.search(r"\bcm\s*=\s*([0-9eE.+-]+)", m_soma.group(1), flags=re.IGNORECASE)
        if mc:
            cm = float(mc.group(1))
    return cm, g_pas


def tau_ms_hoc_soma_proxy(cm: float, g_pas: float) -> float:
    """Lumped RC proxy: τ [ms] ≈ (cm [µF/cm²]) / (g_pas [S/cm²]) × 1e-3.

    With NEURON-style specific capacitance and leak conductance density, τ is
    independent of compartment area (both scale with area).
    """
    if not (cm > 0.0 and g_pas > 0.0):
        raise ValueError(f"need positive cm and g_pas, got cm={cm!r} g_pas={g_pas!r}")
    return float(cm / g_pas * 1e-3)


def validate_tau_ms_json(data: dict[str, Any]) -> dict[str, float]:
    """Validate loaded JSON for ``nn_model`` consumption; return tau_ms map."""
    if int(data.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version (expected {SCHEMA_VERSION})")
    tm = data.get("tau_ms")
    if not isinstance(tm, dict):
        raise ValueError("tau_ms must be an object")
    out: dict[str, float] = {}
    for k in CELL_CLASSES:
        if k not in tm:
            raise ValueError(f"missing tau_ms.{k}")
        v = float(tm[k])
        if not (v > 0.0 and v < 1e6):
            raise ValueError(f"tau_ms.{k} out of range: {v!r}")
        out[k] = v
    return out


def write_tau_json(
    path: Path,
    *,
    tau_ms: dict[str, float],
    source: SourceKind,
    circuit_config: Path,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "circuit_config": str(circuit_config.resolve()),
        "tau_ms": {k: float(tau_ms[k]) for k in CELL_CLASSES},
        "formula_hoc_proxy": "tau_ms = cm_somatic_uF_per_cm2 / g_pas_S_per_cm2 * 1e-3",
        "literature_reference_tau_ms": dict(LITERATURE_TAU_MS),
    }
    if extra:
        doc.update(extra)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
