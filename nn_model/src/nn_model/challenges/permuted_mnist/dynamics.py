"""Dynamics presets for p-MNIST training."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DynamicsPreset:
    global_gain: float
    inh_gain: float
    input_scale: float
    gamma_in_init: float


PRESETS: dict[str, DynamicsPreset] = {
    "pmnist_learning": DynamicsPreset(
        global_gain=0.8,
        inh_gain=2.0,
        input_scale=0.1,
        gamma_in_init=0.1,
    ),
}


def apply_dynamics_preset(name: str) -> DynamicsPreset:
    key = str(name).strip().lower()
    if key not in PRESETS:
        raise KeyError(f"unknown dynamics preset {name!r}; known={sorted(PRESETS)}")
    return PRESETS[key]
