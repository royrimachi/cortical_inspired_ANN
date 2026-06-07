"""Biological cortical model configuration (GRU-bio / RNN-bio)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ReadoutPool = Literal["last", "mean_tail"]
CellType = Literal[
    "gru_bio",
    "gru_bio_no_dale_plastic",
    "gru_bio_shared_weff",
    "rnn_bio",
    "rnn_bio_full",
]

_CELL_TYPE_ALIASES: dict[str, CellType] = {
    "gru_gated": "gru_bio",
    "elman_pc": "rnn_bio",
    "elman_full": "rnn_bio_full",
}


def normalize_cell_type(raw: str) -> CellType:
    """Map legacy checkpoint cell_type strings to current enum."""
    key = str(raw).strip()
    if key in _CELL_TYPE_ALIASES:
        return _CELL_TYPE_ALIASES[key]
    if key in (
        "gru_bio",
        "gru_bio_no_dale_plastic",
        "gru_bio_shared_weff",
        "rnn_bio",
        "rnn_bio_full",
    ):
        return key  # type: ignore[return-value]
    raise ValueError(f"unknown cell_type {raw!r}")


def _default_artifacts_dir() -> Path:
    env = os.environ.get("CORTICAL_V2_PREP_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (
        Path(__file__).resolve().parents[3] / "cortical_v2_prep" / "artifacts" / "H512"
    )


TauSource = Literal["builtin", "extracted"]


@dataclass(frozen=True)
class BioCellConfig:
    artifacts_dir: Path = _default_artifacts_dir()
    cell_type: CellType = "gru_bio"
    lambda_r: float = 1.0
    lambda_z: float = 1.0
    lambda_h: float = 1.0
    lambda_rec: float = 1.0
    fan_in_normalize: bool = True
    fan_in_eps: float = 1e-6
    leak_enabled: bool = True
    dt_ms: float = 1.0
    bias_r_init: float = 2.0
    bias_z_init: float = 0.0
    bias_h_init: float = 0.0
    bias_rec_init: float = 0.0
    # Clamp (pre + drive + b) before tanh on Elman; None disables. Ungated recurrence
    # can push pre into flat tanh regions without reset gates.
    pre_tanh_clip: float | None = None
    dtype: str = "float32"
    tau_config: Path | None = None
    # GRU variants only; defaults preserve current behavior.
    enforce_plastic_dale: bool = True
    share_recurrent_stack_across_gates: bool = False


_DEFAULT_THALAMIC_TARGETS: tuple[str, ...] = ("L4_PC", "L6_PC")
_DEFAULT_READOUT_BINS: tuple[str, ...] = ("L23_PC", "L5_PC")


@dataclass(frozen=True)
class BioModelConfig:
    """Full p-MNIST biological model + minimal training defaults."""

    cell: BioCellConfig = field(default_factory=BioCellConfig)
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
    thalamic_targets: tuple[str, ...] = _DEFAULT_THALAMIC_TARGETS
    readout_bins: tuple[str, ...] = _DEFAULT_READOUT_BINS

    def resolve_cache_path(self) -> Path:
        if self.cache_path is not None:
            return Path(self.cache_path).resolve()
        return self.cell.artifacts_dir / f"pmnist_cache_p{self.pixels_per_step}.pt"
