"""p-MNIST challenge: permutation, shapes, BioTaskModel forward, registry."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nn_model.challenges.permuted_mnist.dataset import (
    PIXELS_PER_IMAGE,
    PermutedMNISTDataset,
    build_permutation,
    collate_pmnist,
)
from nn_model.challenges.permuted_mnist.model import build_pmnist_task_model
from nn_model.challenges.permuted_mnist.model_pmnist import PMNISTBioTaskModel
from nn_model.challenges.permuted_mnist.sanity import check_permutation_reproducible
from nn_model.challenges.registry import get
from nn_model.challenges.whisker_frequency.model import BioTaskModel
from nn_model.rnn import build_bio_block_sparse_rnn_from_blueprint

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "toy_blueprint.csv"


class _FakeMNIST(list):
    """Minimal stand-in for torchvision MNIST samples."""

    def __init__(self, n: int = 16) -> None:
        super().__init__()
        for i in range(n):
            img = torch.rand(1, 28, 28)
            self.append((img, i % 10))


def test_permutation_reproducible() -> None:
    assert check_permutation_reproducible(42)


def test_permuted_dataset_shapes() -> None:
    perm = build_permutation(0)
    ds1 = PermutedMNISTDataset(_FakeMNIST(4), perm, pixels_per_step=1)
    u, y = ds1[0]
    assert u.shape == (784, 1)
    assert 0 <= y <= 9

    ds4 = PermutedMNISTDataset(_FakeMNIST(4), perm, pixels_per_step=4)
    u4, _ = ds4[0]
    assert u4.shape == (196, 4)

    batch = collate_pmnist([ds1[0], ds1[1]])
    assert batch.u.shape == (2, 784, 1)
    assert batch.labels.shape == (2,)


def test_bio_task_model_num_classes_and_input_scale() -> None:
    rnn = build_bio_block_sparse_rnn_from_blueprint(
        FIXTURE,
        tau=0.01,
        n_per_bin=2,
        input_dim=1,
        global_gain=0.5,
        leak_enabled=False,
    )
    model = BioTaskModel(rnn, num_classes=10, input_scale=0.1, readout_pool="mean_full")
    u = torch.rand(2, 20, 1)
    logits = model(u)
    assert logits.shape == (2, 10)
    u_scaled = model.rnn.pre_activation(
        model.initial_state(2, device=u.device, dtype=u.dtype),
        u[0, 0:1, :] * 0.1,
    )
    assert torch.isfinite(u_scaled).all()


def test_build_pmnist_task_model_forward() -> None:
    model = build_pmnist_task_model(
        FIXTURE,
        n_per_bin=2,
        n_per_bin_mode="uniform",
        pixels_per_step=1,
        input_scale=0.1,
        global_gain=0.5,
        inh_gain=2.0,
        leak_enabled=False,
        readout_pool="last",
        seed=0,
    )
    assert isinstance(model, PMNISTBioTaskModel)
    u = torch.rand(2, 32, 1)
    logits = model(u)
    assert logits.shape == (2, 10)
    assert float(model.rnn.B_in.abs().sum()) > 0
    g = float(model.effective_input_scale().item())
    assert g == pytest.approx(0.1, rel=0.01)


def test_plasticity_stage_thalamus_freezes_blocks() -> None:
    model = build_pmnist_task_model(FIXTURE, n_per_bin=2, leak_enabled=False, seed=0)
    from nn_model.challenges.training import apply_plasticity_stage

    apply_plasticity_stage(model, "thalamus")
    assert model.rnn.B_in.requires_grad
    assert not any(p.requires_grad for p in model.rnn.linear.blocks.parameters())


def test_registry_permuted_mnist() -> None:
    import nn_model.challenges.permuted_mnist.train_loop as _pm  # noqa: F401

    fn = get("permuted_mnist")
    assert callable(fn)


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = build_pmnist_task_model(
        FIXTURE,
        n_per_bin=2,
        input_scale=0.1,
        leak_enabled=False,
        seed=0,
    )
    ckpt_path = tmp_path / "best_val_acc.pt"
    perm = build_permutation(7)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "perm": perm,
            "input_scale": 0.1,
            "pixels_per_step": 1,
        },
        ckpt_path,
    )
    ckpt = torch.load(ckpt_path, weights_only=False)
    model2 = build_pmnist_task_model(FIXTURE, n_per_bin=2, input_scale=0.1, leak_enabled=False, seed=1)
    model2.load_state_dict(ckpt["model_state_dict"])
    u = torch.rand(1, 16, 1)
    assert torch.allclose(model(u), model2(u), atol=1e-5)


@pytest.mark.slow
def test_gate_g0_sklearn_smoke() -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("torchvision")
    from nn_model.challenges.permuted_mnist.sanity import run_gate_g0

    out = run_gate_g0(val_size=1000, max_train_batches=10)
    assert out["val_acc"] > 0.85
