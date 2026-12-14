"""Tests for nn_model_biological.common.eval."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from nn_model_biological.common.eval import (
    clamp_eval_batch_size,
    load_perm_from_cache,
    sequence_to_image,
)
from nn_model_biological.common.experiment import RunSpec, run_experiment


def test_sequence_to_image_inverts_forward_perm_nontrivial_head() -> None:
    """Non-identity perm on first 4 pixels (embedded in 784-D p-MNIST layout)."""
    perm = torch.arange(784)
    perm[:4] = torch.tensor([3, 0, 1, 2])
    flat_orig = torch.zeros(784)
    flat_orig[:4] = torch.tensor([0.0, 0.25, 0.5, 0.75])
    flat_perm = flat_orig[perm]
    seq = flat_perm.view(49, 16)
    img = sequence_to_image(seq, perm)
    assert torch.allclose(img.reshape(-1), flat_orig, atol=1e-6)


def test_sequence_to_image_randperm_784_roundtrip() -> None:
    g = torch.Generator()
    g.manual_seed(0)
    perm = torch.randperm(784, generator=g)
    flat_orig = torch.linspace(0, 1, 784)
    flat_perm = flat_orig[perm]
    seq = flat_perm.view(49, 16)
    img = sequence_to_image(seq, perm)
    assert torch.allclose(img.reshape(-1), flat_orig, atol=1e-5)


def test_load_perm_from_cache(tiny_cache_with_perm: Path) -> None:
    perm = load_perm_from_cache(tiny_cache_with_perm)
    assert perm.shape == (784,)


def test_clamp_eval_batch_size() -> None:
    assert clamp_eval_batch_size(64) == 64
    with pytest.warns(UserWarning):
        assert clamp_eval_batch_size(512) == 256


@pytest.fixture
def tiny_cache_with_perm(tmp_path: Path) -> Path:
    path = tmp_path / "pmnist_cache_p4.pt"
    torch.save(
        {
            "pixels_per_step": 4,
            "perm": torch.arange(784),
            "train_u": torch.rand(8, 4, 4),
            "train_y": torch.randint(0, 10, (8,)),
            "val_u": torch.rand(4, 4, 4),
            "val_y": torch.randint(0, 10, (4,)),
            "test_u": torch.rand(4, 4, 4),
            "test_y": torch.randint(0, 10, (4,)),
        },
        path,
    )
    return path


def test_load_model_from_run_weights_only(
    tmp_path: Path,
    m2_toy_topo,
    tiny_cache_with_perm: Path,
) -> None:
    topo_files = Path(__file__).resolve().parents[3] / "cortical_v2_prep" / "artifacts"
    if not (topo_files / "topology.pt").is_file():
        pytest.skip("prod topology required")
    import shutil

    art = tmp_path / "artifacts"
    art.mkdir()
    for name in ("topology.pt", "w_bio_blocks.pt", "manifest.json"):
        shutil.copy(topo_files / name, art / name)
    shutil.copy(tiny_cache_with_perm, art / "pmnist_cache_p4.pt")

    spec = RunSpec(
        run_id="eval_test",
        pixels_per_step=4,
        epochs=1,
        batch_size=4,
        max_train_batches=1,
        max_val_batches=1,
        output_dir=tmp_path / "run",
    )
    result = run_experiment(spec, artifacts_dir=art, device="cpu")
    from nn_model_biological.common.eval import (
        evaluate_test_split,
        load_model_from_run,
        load_run_config,
    )
    from nn_model_biological.common.task_model import PMNISTBioModel

    cfg_pre, _ = load_run_config(result.output_dir)
    dev_pre = torch.device("cpu")
    stub = PMNISTBioModel.from_artifacts(cfg_pre.cell.artifacts_dir, cfg_pre, device=dev_pre)
    ckpt = result.output_dir / "best_model.pt"
    if not ckpt.is_file():
        torch.save(stub.state_dict(), ckpt)

    model, cfg, dev, cache, perm, _meta = load_model_from_run(result.output_dir, weights_only=True)
    assert perm.numel() == 784
    metrics = evaluate_test_split(model, cache, device=dev, batch_size=4, max_batches=1)
    assert 0.0 <= metrics["test_acc"] <= 1.0
