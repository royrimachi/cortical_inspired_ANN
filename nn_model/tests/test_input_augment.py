"""Tests for nn_model.input_augment."""

from __future__ import annotations

import torch

from nn_model.input_augment import (
    TrainAugmentSpec,
    apply_gaussian_noise,
    apply_packet_silence,
    apply_train_augment,
    build_train_augment,
    train_augment_from_dict,
)


def test_apply_gaussian_noise_preserves_shape() -> None:
    u = torch.rand(4, 28, 28)
    out = apply_gaussian_noise(u, 0.2)
    assert out.shape == u.shape
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_apply_gaussian_noise_identity_at_zero() -> None:
    u = torch.rand(2, 10, 28)
    assert torch.equal(apply_gaussian_noise(u, 0.0), u)


def test_apply_packet_silence_zeros_whole_timesteps() -> None:
    torch.manual_seed(0)
    u = torch.ones(2, 10, 28)
    out = apply_packet_silence(u, 0.2, pixels_per_step=28)
    assert out.shape == u.shape
    silent = (out.sum(dim=2) == 0).sum().item()
    assert silent >= 2


def test_apply_train_augment_noise_only() -> None:
    torch.manual_seed(1)
    u = torch.full((1, 5, 28), 0.5)
    spec = TrainAugmentSpec(noise_sigma=0.2, packet_drop_frac=0.0)
    out = apply_train_augment(u, spec, pixels_per_step=28)
    assert out.shape == u.shape
    assert not torch.equal(out, u)


def test_apply_train_augment_drop_only() -> None:
    torch.manual_seed(2)
    u = torch.ones(1, 10, 28)
    spec = TrainAugmentSpec(noise_sigma=0.0, packet_drop_frac=0.2)
    out = apply_train_augment(u, spec, pixels_per_step=28)
    assert (out == 0).any()
    assert out.shape == u.shape


def test_build_train_augment_none_when_inactive() -> None:
    assert build_train_augment(None, pixels_per_step=28) is None
    assert (
        build_train_augment(TrainAugmentSpec(), pixels_per_step=28) is None
    )


def test_train_augment_from_dict() -> None:
    assert train_augment_from_dict(None) is None
    assert train_augment_from_dict({}) is None
    spec = train_augment_from_dict({"noise_sigma": 0.2, "packet_drop_frac": 0.0})
    assert spec is not None
    assert spec.noise_sigma == 0.2
    assert spec.packet_drop_frac == 0.0
