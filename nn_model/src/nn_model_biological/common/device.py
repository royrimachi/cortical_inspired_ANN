"""Device helpers for V2 training (CPU cache, GPU model)."""

from __future__ import annotations

import torch
import torch.nn as nn


def mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def resolve_device(device_str: str | None) -> torch.device:
    if device_str is not None and device_str.strip():
        d = device_str.strip().lower()
        if d == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if mps_available():
                return torch.device("mps")
            return torch.device("cpu")
        if d == "cuda" or d.startswith("cuda:"):
            if not torch.cuda.is_available():
                return torch.device("cpu")
            return torch.device(device_str.strip())
        if d == "mps" or d.startswith("mps:"):
            if not mps_available():
                return torch.device("cpu")
            return torch.device(device_str.strip())
        return torch.device(device_str.strip())
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if mps_available() and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(int(seed))


def seed_gatekeeper(seed: int, *, disable_tf32: bool = True) -> None:
    """Deterministic seeds for single-batch overfit (cuDNN + optional TF32 off)."""
    seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if disable_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def batch_to_device(
    u: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    *,
    non_blocking: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    pin = non_blocking if non_blocking is not None else device.type == "cuda"
    return u.to(device, non_blocking=pin), y.to(device, non_blocking=pin)


def _device_matches(tensor_device: torch.device, expected: torch.device) -> bool:
    if tensor_device.type != expected.type:
        return False
    if expected.index is not None and tensor_device.index != expected.index:
        return False
    return True


def assert_model_on_device(model: nn.Module, device: torch.device) -> None:
    for name, p in model.named_parameters():
        if not _device_matches(p.device, device):
            raise AssertionError(f"parameter {name} on {p.device}, expected {device}")
    for name, b in model.named_buffers():
        if not _device_matches(b.device, device):
            raise AssertionError(f"buffer {name} on {b.device}, expected {device}")
