"""One-batch gradient smoke on pure (guard=false) sparse H512 artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from nn_model_biological.common.data import load_pmnist_cache, make_loaders
from nn_model_biological.common.task_model import PMNISTBioModel
from nn_model_biological.config import BioCellConfig, BioModelConfig

_PREP = Path(__file__).resolve().parents[2] / ".." / "cortical_v2_prep" / "artifacts"
PURE_DIRS = {
    "bernoulli_pure": _PREP / "H512_within_bernoulli_pure",
    "fixedk_pure": _PREP / "H512_within_fixedk_pure",
    "bernoulli_pure_H1024": _PREP / "H1024_within_bernoulli_pure",
    "fixedk_pure_H1024": _PREP / "H1024_within_fixedk_pure",
}


def _pure_artifact(name: str) -> Path | None:
    p = PURE_DIRS[name].resolve()
    if (p / "topology.pt").is_file() and (p / "pmnist_cache_p16.pt").is_file():
        return p
    return None


@pytest.mark.parametrize("variant", list(PURE_DIRS))
def test_sparse_pure_one_batch_grad(variant: str) -> None:
    art = _pure_artifact(variant)
    if art is None:
        pytest.skip(f"pure artifacts or p16 cache missing for {variant}")

    cache_path = art / "pmnist_cache_p16.pt"
    cache = load_pmnist_cache(cache_path, map_location="cpu")
    cfg = BioModelConfig(
        cell=BioCellConfig(artifacts_dir=art),
        input_dim=cache.input_dim,
        pixels_per_step=16,
        cache_path=cache_path,
    )
    model = PMNISTBioModel.from_artifacts(art, cfg, device="cpu")
    # H1024 is heavier even in dense mode; keep CPU smoke conservative.
    batch_size = 4 if "H1024" in variant else 8
    train_loader, _, _ = make_loaders(cache, batch_size=batch_size, device=torch.device("cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()

    u, y = next(iter(train_loader))
    opt.zero_grad(set_to_none=True)
    logits = model(u)
    assert torch.isfinite(logits).all()
    loss = crit(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    model.thalamus.clamp_masked_weights()

    cell = model.cell
    for stack in (cell.gates_r, cell.gates_z, cell.gates_h):
        g = stack.delta_theta.grad
        assert g is not None
        m_pos = stack.M_dense > 0.5
        assert float(g[~m_pos].abs().sum().item()) == 0.0
        assert float(g[m_pos].abs().sum().item()) > 0.0
        assert stack.W_bio.grad is None
