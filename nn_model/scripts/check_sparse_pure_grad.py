#!/usr/bin/env python3
"""One-batch gradient smoke test for pure (guard=false) sparse H512 artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from nn_model_biological.common.data import load_pmnist_cache, make_loaders
from nn_model_biological.common.device import batch_to_device, resolve_device
from nn_model_biological.common.task_model import PMNISTBioModel
from nn_model_biological.config import BioCellConfig, BioModelConfig


def _gate_stacks(model: PMNISTBioModel) -> list[tuple[str, object]]:
    cell = model.cell
    if hasattr(cell, "gates_r"):
        return [
            ("gates_r", cell.gates_r),
            ("gates_z", cell.gates_z),
            ("gates_h", cell.gates_h),
        ]
    return [("gates_rec", cell.gates_rec)]


def audit_structure(model: PMNISTBioModel) -> dict[str, int | float]:
    dead_rows = 0
    dead_cols = 0
    blocks = 0
    m_nnz = 0
    for _name, stack in _gate_stacks(model):
        m = stack.M_dense > 0.5
        m_nnz = int(m.sum().item())
        B = int(model.cell.offsets.shape[0] - 1)
        offsets = model.cell.offsets.cpu().numpy()
        for s in range(B):
            for t in range(B):
                t0, t1 = int(offsets[t]), int(offsets[t + 1])
                s0, s1 = int(offsets[s]), int(offsets[s + 1])
                block = m[t0:t1, s0:s1]
                if not block.any():
                    continue
                blocks += 1
                dead_rows += int((block.sum(dim=1) == 0).sum().item())
                dead_cols += int((block.sum(dim=0) == 0).sum().item())
        break
    return {
        "M_dense_nnz": m_nnz,
        "active_blocks": blocks,
        "dead_rows_in_blocks": dead_rows,
        "dead_cols_in_blocks": dead_cols,
    }


def audit_gradients(model: PMNISTBioModel) -> dict[str, float | bool]:
    out: dict[str, float | bool] = {}
    for name, stack in _gate_stacks(model):
        g = stack.delta_theta.grad
        assert g is not None
        m_pos = stack.M_dense > 0.5
        m_zero = ~m_pos
        masked_grad_sum = float(g[m_zero].abs().sum().item())
        active_grad_sum = float(g[m_pos].abs().sum().item())
        out[f"{name}_masked_grad_sum"] = masked_grad_sum
        out[f"{name}_active_grad_sum"] = active_grad_sum
        out[f"{name}_active_grad_ok"] = active_grad_sum > 0.0
        out[f"{name}_masked_grad_ok"] = masked_grad_sum == 0.0
    return out


def run_grad_smoke(
    artifacts_dir: Path,
    *,
    device: str = "cpu",
    batch_size: int = 8,
    pixels_per_step: int = 16,
    cell_type: str = "gru_bio",
) -> dict:
    art = Path(artifacts_dir).expanduser().resolve()
    cache_path = art / f"pmnist_cache_p{pixels_per_step}.pt"
    if not cache_path.is_file():
        raise FileNotFoundError(f"missing cache: {cache_path}")

    cache = load_pmnist_cache(cache_path, map_location="cpu")
    cfg = BioModelConfig(
        cell=BioCellConfig(artifacts_dir=art, cell_type=cell_type),  # type: ignore[arg-type]
        input_dim=cache.input_dim,
        pixels_per_step=pixels_per_step,
        cache_path=cache_path,
    )

    dev = resolve_device(device)
    model = PMNISTBioModel.from_artifacts(art, cfg, device=dev)
    struct = audit_structure(model)

    train_loader, _, _ = make_loaders(cache, batch_size=batch_size, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()

    losses: list[float] = []
    u0, y0 = next(iter(train_loader))
    u0, y0 = batch_to_device(u0, y0, dev)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        logits = model(u0)
        loss = crit(logits, y0)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        loss.backward()
        opt.step()
        model.thalamus.clamp_masked_weights()
        losses.append(float(loss.item()))

    grads = audit_gradients(model)
    ok = all(
        grads[f"{name}_active_grad_ok"] and grads[f"{name}_masked_grad_ok"]
        for name, _ in _gate_stacks(model)
    )
    return {
        "artifacts_dir": str(art),
        "cell_type": cell_type,
        "loss_first": float(losses[0]),
        "loss_last": float(losses[-1]),
        "pass": ok,
        **struct,
        **grads,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts",
        type=Path,
        required=True,
        help="Path to cortical_v2_prep artifact directory",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--pixels-per-step", type=int, default=16)
    parser.add_argument("--cell-type", type=str, default="gru_bio")
    args = parser.parse_args()

    report = None
    last_err: Exception | None = None
    for bs in (int(args.batch_size), 2):
        try:
            report = run_grad_smoke(
                args.artifacts,
                device=args.device,
                batch_size=bs,
                pixels_per_step=args.pixels_per_step,
                cell_type=args.cell_type,
            )
            report["batch_size_used"] = bs
            break
        except RuntimeError as e:
            last_err = e
            msg = str(e).lower()
            if "out of memory" in msg or "cuda" in msg:
                continue
            raise
    if report is None:
        raise RuntimeError(f"preflight failed: {last_err}")
    for k, v in report.items():
        print(f"{k}: {v}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
