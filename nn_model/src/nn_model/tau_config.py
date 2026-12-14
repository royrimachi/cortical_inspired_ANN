"""Load membrane τ (ms) for Phase-3 leak from JSON; optional env and CLI overrides."""

from __future__ import annotations

import json
import os
from pathlib import Path

# Legacy nn_model defaults (also literature fallback in extraction).
DEFAULT_TAU_PC_MS = 20.0
DEFAULT_TAU_PV_MS = 10.0
DEFAULT_TAU_SST_MS = 15.0
DEFAULT_TAU_VIP_MS = 15.0


def effective_tau_config_path(tau_config: Path | None) -> Path | None:
    """Return path to JSON if ``--tau-config`` or ``PARTI_TAU_M_JSON`` points to an existing file."""
    p = tau_config
    if p is None:
        env_p = os.environ.get("PARTI_TAU_M_JSON", "").strip()
        if env_p:
            p = Path(env_p).expanduser()
    if p is None:
        return None
    p = p.expanduser()
    return p if p.is_file() else None


def _read_tau_json(path: Path) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    tm = raw.get("tau_ms")
    if not isinstance(tm, dict):
        raise ValueError(f"{path}: missing tau_ms object")
    out: dict[str, float] = {}
    for k in ("PC", "PV", "SST", "VIP"):
        if k not in tm:
            raise ValueError(f"{path}: missing tau_ms.{k}")
        v = float(tm[k])
        if not (v > 0.0 and v < 1e6):
            raise ValueError(f"{path}: invalid tau_ms.{k}={v!r}")
        out[k] = v
    return out


def resolve_tau_ms(
    *,
    tau_config: Path | None,
    tau_pc_ms: float | None,
    tau_pv_ms: float | None,
    tau_sst_ms: float | None,
    tau_vip_ms: float | None,
) -> tuple[float, float, float, float]:
    """Resolve (τ_PC, τ_PV, τ_SST, τ_VIP) in ms.

    Precedence per component: explicit CLI value (non-``None``) overrides JSON / defaults.
    JSON path: ``tau_config`` if set, else ``PARTI_TAU_M_JSON`` env if set and file exists.
    Base defaults match legacy CLIs when no file and no overrides.
    """
    path = effective_tau_config_path(tau_config)

    base_pc = DEFAULT_TAU_PC_MS
    base_pv = DEFAULT_TAU_PV_MS
    base_sst = DEFAULT_TAU_SST_MS
    base_vip = DEFAULT_TAU_VIP_MS
    if path is not None and path.is_file():
        m = _read_tau_json(path)
        base_pc = m["PC"]
        base_pv = m["PV"]
        base_sst = m["SST"]
        base_vip = m["VIP"]

    return (
        float(tau_pc_ms) if tau_pc_ms is not None else base_pc,
        float(tau_pv_ms) if tau_pv_ms is not None else base_pv,
        float(tau_sst_ms) if tau_sst_ms is not None else base_sst,
        float(tau_vip_ms) if tau_vip_ms is not None else base_vip,
    )


def tau_summary_line(
    *,
    tau_config: Path | None,
    tau_pc_ms: float,
    tau_pv_ms: float,
    tau_sst_ms: float,
    tau_vip_ms: float,
) -> str:
    eff = effective_tau_config_path(tau_config)
    if eff is not None:
        src = str(eff)
    else:
        src = "defaults"
    return (
        f"tau_m_ms PC={tau_pc_ms:g} PV={tau_pv_ms:g} SST={tau_sst_ms:g} VIP={tau_vip_ms:g} "
        f"(source={src})"
    )
