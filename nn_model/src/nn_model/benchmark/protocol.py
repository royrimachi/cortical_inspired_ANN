"""YAML benchmark protocol loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class StressConfig:
    noise_sigmas: list[float] = field(default_factory=lambda: [0.0, 0.05, 0.1, 0.2])
    chunk_dropout_fracs: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.2])
    truncated_fractions: list[float] = field(default_factory=lambda: [1.0, 0.75, 0.5])
    perm_ood_cache_path: str | None = None


@dataclass
class BenchmarkProtocol:
    suite_id: str
    pixels_per_step: int
    cortical_ref_key: str
    train_families: list[str]
    phases: list[str]
    device: str | None = None
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    epochs_override: int | None = None
    stress: StressConfig = field(default_factory=StressConfig)
    refs_path: str | None = None
    verdict_epsilon_pp: float = 0.1
    show_storage_ledger: bool = False
    param_match_target: str = "trainable_A"
    output_layout: str = "benchmark"

    @property
    def seq_len(self) -> int:
        return 784 // int(self.pixels_per_step)


def load_protocol(path: Path) -> BenchmarkProtocol:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    stress_raw = raw.get("stress") or {}
    stress = StressConfig(
        noise_sigmas=list(stress_raw.get("noise_sigmas", [0.0, 0.05, 0.1, 0.2])),
        chunk_dropout_fracs=list(stress_raw.get("chunk_dropout_fracs", [0.0, 0.1, 0.2])),
        truncated_fractions=list(stress_raw.get("truncated_fractions", [1.0, 0.75, 0.5])),
        perm_ood_cache_path=stress_raw.get("perm_ood_cache_path"),
    )
    return BenchmarkProtocol(
        suite_id=str(raw.get("suite_id", "benchmark")),
        pixels_per_step=int(raw["pixels_per_step"]),
        cortical_ref_key=str(raw.get("cortical_ref_key", f"p{raw['pixels_per_step']}_cortical")),
        train_families=list(raw.get("train_families", ["gru", "rnn"])),
        phases=list(raw.get("phases", ["train", "eval", "report"])),
        device=raw.get("device"),
        max_train_batches=raw.get("max_train_batches"),
        max_val_batches=raw.get("max_val_batches"),
        epochs_override=raw.get("epochs_override"),
        stress=stress,
        refs_path=raw.get("refs_path"),
        verdict_epsilon_pp=float(raw.get("verdict_epsilon_pp", 0.1)),
        show_storage_ledger=bool(raw.get("show_storage_ledger", False)),
        param_match_target=str(raw.get("param_match_target", "trainable_A")),
        output_layout=str(raw.get("output_layout", "benchmark")),
    )
