"""Load YAML configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

_PKG_ROOT = Path(__file__).resolve().parents[2]
WithinBlockMode = Literal["none", "bernoulli", "fixed_k"]


@dataclass
class PrepConfig:
    blueprint_csv: Path
    artifacts_dir: Path
    mnist_root: Path
    tau_mask: float
    H_ceiling: int
    n_floor: int
    seed: int
    w_bio_seed: int
    mass_min: float
    use_distance_scaling: bool
    use_synapse_multiplicity: bool
    synapse_mult_cap: float
    spatial_lambda: float
    within_block_mode: WithinBlockMode
    within_block_seed: int
    within_block_enforce_min_per_row_col: bool
    perm_seed: int
    pixels_per_step: int
    val_size: int
    val_seed: int
    g0_n_samples: int
    g0_val_samples: int
    g0_seed: int
    g0_acc_threshold: float


def _resolve_path(base: Path, p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path.resolve()
    return (base / path).resolve()


def load_config(path: Path | None = None) -> PrepConfig:
    cfg_path = path or (_PKG_ROOT / "configs" / "default.yaml")
    base = _PKG_ROOT
    with cfg_path.open(encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    mode = str(raw.get("within_block_mode", "none")).strip().lower()
    if mode not in {"none", "bernoulli", "fixed_k"}:
        raise ValueError(f"within_block_mode must be one of none|bernoulli|fixed_k, got {mode!r}")

    return PrepConfig(
        blueprint_csv=_resolve_path(base, raw["blueprint_csv"]),
        artifacts_dir=_resolve_path(base, raw.get("artifacts_dir", "artifacts")),
        mnist_root=_resolve_path(base, raw.get("mnist_root", "data/mnist")),
        tau_mask=float(raw.get("tau_mask", 0.01)),
        H_ceiling=int(raw.get("H_ceiling", 512)),
        n_floor=int(raw.get("n_floor", 4)),
        seed=int(raw.get("seed", 42)),
        w_bio_seed=int(raw.get("w_bio_seed", 42)),
        mass_min=float(raw.get("mass_min", 1e-4)),
        use_distance_scaling=bool(raw.get("use_distance_scaling", True)),
        use_synapse_multiplicity=bool(raw.get("use_synapse_multiplicity", True)),
        synapse_mult_cap=float(raw.get("synapse_mult_cap", 1000.0)),
        spatial_lambda=float(raw.get("spatial_lambda", 250.0)),
        within_block_mode=mode,  # type: ignore[arg-type]
        within_block_seed=int(raw.get("within_block_seed", 42)),
        within_block_enforce_min_per_row_col=bool(
            raw.get("within_block_enforce_min_per_row_col", True)
        ),
        perm_seed=int(raw.get("perm_seed", 0)),
        pixels_per_step=int(raw.get("pixels_per_step", 4)),
        val_size=int(raw.get("val_size", 5000)),
        val_seed=int(raw.get("val_seed", 42)),
        g0_n_samples=int(raw.get("g0_n_samples", 5000)),
        g0_val_samples=int(raw.get("g0_val_samples", 1000)),
        g0_seed=int(raw.get("g0_seed", 0)),
        g0_acc_threshold=float(raw.get("g0_acc_threshold", 0.85)),
    )
