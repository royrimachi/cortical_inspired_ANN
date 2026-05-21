"""Shared training utilities (freeze policy, metrics, p-MNIST plasticity)."""

from __future__ import annotations

import torch.nn as nn

from nn_model.rnn import BioBlockSparseRNN


def set_rnn_trainable(rnn: nn.Module, trainable: bool) -> None:
    for p in rnn.parameters():
        p.requires_grad = bool(trainable)


def set_module_trainable(mod: nn.Module, trainable: bool) -> None:
    for p in mod.parameters():
        p.requires_grad = bool(trainable)


def set_block_theta_trainable(rnn: BioBlockSparseRNN, trainable: bool) -> None:
    """Train/freeze conductance ``Theta`` blocks only."""
    lin = rnn.linear
    if hasattr(lin, "deltas"):
        for p in lin.deltas.parameters():  # type: ignore[attr-defined]
            p.requires_grad = bool(trainable)
        return
    for p in lin.blocks.parameters():
        p.requires_grad = bool(trainable)


def set_thalamic_trainable(rnn: BioBlockSparseRNN, trainable: bool) -> None:
    """Train/freeze thalamic input matrices and global bias."""
    for name in ("B_in", "B_in_l5", "bias"):
        p = getattr(rnn, name, None)
        if p is not None and isinstance(p, nn.Parameter):
            p.requires_grad = bool(trainable)


def apply_plasticity_stage(model: nn.Module, stage: str) -> None:
    """Bio-aligned plasticity stages for p-MNIST.

    - ``thalamus``: ``B_in``, bias, head [, ``gamma_in``]; block ``Theta`` frozen.
    - ``full``: all RNN + head (+ ``gamma_in``) trainable.
    """
    from nn_model.challenges.permuted_mnist.model_pmnist import PMNISTBioTaskModel

    if not isinstance(model, (PMNISTBioTaskModel,)):
        # BioTaskModel fallback
        rnn = model.rnn  # type: ignore[attr-defined]
        set_rnn_trainable(rnn, stage == "full")
        set_module_trainable(model.head, True)  # type: ignore[attr-defined]
        return

    rnn = model.rnn
    set_module_trainable(model.head, True)
    if getattr(model, "learnable_input_gain", False) and hasattr(model, "gamma_in"):
        model.gamma_in.requires_grad = True  # type: ignore[union-attr]

    if stage == "thalamus":
        set_thalamic_trainable(rnn, True)
        set_block_theta_trainable(rnn, False)
    elif stage == "full":
        set_thalamic_trainable(rnn, True)
        set_block_theta_trainable(rnn, True)
    else:
        raise ValueError(f"unknown plasticity stage {stage!r}; use 'thalamus' or 'full'")


def pmnist_param_groups(
    model: nn.Module,
    *,
    lr: float,
    lr_blocks_scale: float = 0.3,
) -> list[dict]:
    """Adam param groups: faster thalamus/head, slower block conductances."""
    from nn_model.challenges.permuted_mnist.model_pmnist import PMNISTBioTaskModel

    lr_head = float(lr)
    lr_block = float(lr) * float(lr_blocks_scale)
    block_params: list[nn.Parameter] = []
    fast_params: list[nn.Parameter] = []

    if isinstance(model, PMNISTBioTaskModel):
        lin = model.rnn.linear
        if hasattr(lin, "deltas"):
            block_params.extend(lin.deltas.parameters())  # type: ignore[attr-defined]
        else:
            block_params.extend(lin.blocks.parameters())
        block_ids = {id(p) for p in block_params}
        for p in model.parameters():
            if not p.requires_grad or id(p) in block_ids:
                continue
            fast_params.append(p)
    else:
        for p in model.parameters():
            if p.requires_grad:
                fast_params.append(p)

    groups: list[dict] = []
    if fast_params:
        groups.append({"params": fast_params, "lr": lr_head})
    if block_params and any(p.requires_grad for p in block_params):
        groups.append({"params": [p for p in block_params if p.requires_grad], "lr": lr_block})
    return groups


def accuracy_from_logits(logits: "torch.Tensor", y: "torch.Tensor") -> float:
    import torch

    pred = logits.argmax(dim=-1)
    return float((pred == y).float().mean().item())
