"""Shared helpers and fair benchmark orchestration for Part I nn_model."""

from nn_model.tau_config import resolve_tau_ms
from nn_model.topology import (
    block_mask_from_p_density,
    cell_class_from_bin_label,
    dale_sign_from_src_labels,
)

__version__ = "0.1.0"

__all__ = [
    "block_mask_from_p_density",
    "cell_class_from_bin_label",
    "dale_sign_from_src_labels",
    "resolve_tau_ms",
]
