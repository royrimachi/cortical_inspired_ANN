"""V2 configuration (cell + task model)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ReadoutPool = Literal["last", "mean_tail"]


def _default_artifacts_dir() -> Path:
    env = os.environ.get("CORTICAL_V2_PREP_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (
        Path(__file__).resolve().parents[4] / "cortical_v2_prep" / "artifacts"
    )


TauSource = Literal["builtin", "extracted"]


@dataclass(frozen=True)
class V2CellConfig:
    artifacts_dir: Path = _default_artifacts_dir()
    lambda_r: float = 1.0
    lambda_z: float = 1.0
    lambda_h: float = 1.0
    fan_in_normalize: bool = True
    fan_in_eps: float = 1e-6
    leak_enabled: bool = True
    dt_ms: float = 1.0
    bias_r_init: float = 2.0
    bias_z_init: float = 0.0
    bias_h_init: float = 0.0
    dtype: str = "float32"
    tau_config: Path | None = None


@dataclass(frozen=True)
class V2ModelConfig:
    """Full p-MNIST V2 model + minimal training defaults."""

    cell: V2CellConfig = field(default_factory=V2CellConfig)
    input_dim: int = 16
    pixels_per_step: int = 16
    num_classes: int = 10
    readout_pool: ReadoutPool = "last"
    readout_tail_steps: int = 5
    cache_path: Path | None = None
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip_max: float = 0.0
    batch_size: int = 64
    epochs: int = 5
    num_workers: int = 0

    def resolve_cache_path(self) -> Path:
        if self.cache_path is not None:
            return Path(self.cache_path).resolve()
        return self.cell.artifacts_dir / f"pmnist_cache_p{self.pixels_per_step}.pt"
