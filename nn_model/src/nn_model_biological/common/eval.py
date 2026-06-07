"""Evaluate saved V2 runs and visualize p-MNIST predictions.

Display unpermute matches cortical_v2_prep.verify._plot_mnist_visuals (Form A).
Do not use flat_perm[perm] — that re-applies the forward permute incorrectly.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nn_model_biological.config import (
    CellType,
    ReadoutPool,
    BioCellConfig,
    BioModelConfig,
    _DEFAULT_READOUT_BINS,
    _DEFAULT_THALAMIC_TARGETS,
    normalize_cell_type,
)
from nn_model_biological.common.data import PMNISTCache, batch_to_device, load_pmnist_cache, make_loaders
from nn_model_biological.common.device import resolve_device
from nn_model_biological.common.experiment import evaluate_loader
from nn_model_biological.common.task_model import PMNISTBioModel
from nn_model.run_layout import resolve_eval_cache_path

__all__ = [
    "DEFAULT_EVAL_BATCH_SIZE",
    "MAX_EVAL_BATCH_SIZE",
    "load_perm_from_cache",
    "load_run_config",
    "load_model_from_run",
    "sequence_to_image",
    "clamp_eval_batch_size",
    "evaluate_sequences",
    "evaluate_test_split",
    "collect_predictions",
    "predict_batch",
    "plot_predictions",
    "plot_confusion_matrix",
    "misclassified_indices",
    "random_test_indices",
    "make_spot_check_widget",
]

DEFAULT_EVAL_BATCH_SIZE = 128
MAX_EVAL_BATCH_SIZE = 256
_PIX = 28 * 28


def load_perm_from_cache(cache_path: Path) -> torch.Tensor:
    """Load the fixed permutation vector from a p-MNIST cache file."""
    path = Path(cache_path).expanduser().resolve()
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if "perm" not in obj:
        raise KeyError(f"{path} missing 'perm' key")
    perm = obj["perm"].long().view(-1)
    if int(perm.numel()) != _PIX:
        raise ValueError(f"perm length {perm.numel()} != {_PIX}")
    return perm


def sequence_to_image(seq: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Unpermute a model sequence to a 28x28 MNIST image for display.

    Cache build: flat_perm[k] = flat_orig[perm[k]] (mnist_cache._flatten_sequences).
    Inverse (verify.py): img[perm] = flat_perm.
    """
    flat_perm = seq.reshape(-1).float().cpu()
    if int(flat_perm.numel()) != _PIX:
        raise ValueError(f"sequence must have {_PIX} values, got {flat_perm.numel()}")
    perm = perm.long().view(-1).cpu()
    if int(perm.numel()) != _PIX:
        raise ValueError(f"perm length {perm.numel()} != {_PIX}")
    img = torch.zeros(_PIX, dtype=flat_perm.dtype)
    img[perm] = flat_perm
    return img.view(28, 28)


def clamp_eval_batch_size(batch_size: int) -> int:
    """Clamp eval batch size to a safe upper bound."""
    bs = int(batch_size)
    if bs < 1:
        raise ValueError(f"batch_size must be >= 1, got {bs}")
    if bs > MAX_EVAL_BATCH_SIZE:
        warnings.warn(
            f"eval batch_size {bs} capped to {MAX_EVAL_BATCH_SIZE}",
            stacklevel=2,
        )
        return MAX_EVAL_BATCH_SIZE
    return bs


def _resolve_pre_tanh_clip(cell_raw: dict[str, Any], cell_type: CellType) -> float | None:
    if "pre_tanh_clip" in cell_raw and cell_raw["pre_tanh_clip"] is not None:
        return float(cell_raw["pre_tanh_clip"])
    if str(cell_type).startswith("rnn_bio"):
        return 8.0
    return None


def load_run_config(run_dir: Path) -> tuple[BioModelConfig, dict[str, Any]]:
    """Parse config.json from a training run directory."""
    run_dir = Path(run_dir).expanduser().resolve()
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing {cfg_path}")
    raw: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    cell_raw = raw.get("cell", {})
    if not isinstance(cell_raw, dict):
        raise ValueError("config.json 'cell' must be an object")
    cell_type_raw = cell_raw.get("cell_type", raw.get("cell_type", "gru_bio"))
    ct = normalize_cell_type(str(cell_type_raw))
    cell = BioCellConfig(
        artifacts_dir=Path(cell_raw["artifacts_dir"]).expanduser().resolve(),
        cell_type=ct,
        lambda_r=float(cell_raw.get("lambda_r", 1.0)),
        lambda_z=float(cell_raw.get("lambda_z", 1.0)),
        lambda_h=float(cell_raw.get("lambda_h", 1.0)),
        lambda_rec=float(cell_raw.get("lambda_rec", cell_raw.get("lambda_h", 1.0))),
        fan_in_normalize=bool(cell_raw.get("fan_in_normalize", True)),
        fan_in_eps=float(cell_raw.get("fan_in_eps", 1e-6)),
        leak_enabled=bool(cell_raw.get("leak_enabled", True)),
        dt_ms=float(cell_raw.get("dt_ms", 1.0)),
        bias_r_init=float(cell_raw.get("bias_r_init", 2.0)),
        bias_z_init=float(cell_raw.get("bias_z_init", 0.0)),
        bias_h_init=float(cell_raw.get("bias_h_init", 0.0)),
        bias_rec_init=float(cell_raw.get("bias_rec_init", cell_raw.get("bias_h_init", 0.0))),
        pre_tanh_clip=_resolve_pre_tanh_clip(cell_raw, ct),
        dtype=str(cell_raw.get("dtype", "float32")),
        tau_config=(
            Path(cell_raw["tau_config"]).expanduser().resolve()
            if cell_raw.get("tau_config")
            else None
        ),
        enforce_plastic_dale=bool(cell_raw.get("enforce_plastic_dale", True)),
        share_recurrent_stack_across_gates=bool(
            cell_raw.get("share_recurrent_stack_across_gates", False)
        ),
    )
    cache_path = raw.get("cache_path")
    thalamic = raw.get("thalamic_targets")
    readout_bins = raw.get("readout_bins")
    cfg = BioModelConfig(
        cell=cell,
        input_dim=int(raw.get("input_dim", 16)),
        pixels_per_step=int(raw.get("pixels_per_step", 16)),
        num_classes=int(raw.get("num_classes", 10)),
        readout_pool=raw.get("readout_pool", "last"),
        readout_tail_steps=int(raw.get("readout_tail_steps", 5)),
        cache_path=Path(cache_path).resolve() if cache_path else None,
        lr=float(raw.get("lr", 1e-3)),
        weight_decay=float(raw.get("weight_decay", 0.01)),
        grad_clip_max=float(raw.get("grad_clip_max", 0.0)),
        batch_size=int(raw.get("batch_size", 64)),
        epochs=int(raw.get("epochs", 5)),
        num_workers=int(raw.get("num_workers", 0)),
        thalamic_targets=tuple(thalamic) if thalamic else _DEFAULT_THALAMIC_TARGETS,
        readout_bins=tuple(readout_bins) if readout_bins else _DEFAULT_READOUT_BINS,
    )
    if cfg.readout_pool not in ("last", "mean_tail"):
        raise ValueError(f"invalid readout_pool {cfg.readout_pool!r}")
    return cfg, raw


def _load_checkpoint(
    path: Path,
    *,
    weights_only: bool,
) -> dict[str, torch.Tensor]:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=weights_only)
    except Exception as e:
        msg = (
            f"Failed to load checkpoint {path} with weights_only={weights_only}. "
            "V2 runs save a plain state_dict via torch.save(model.state_dict(), ...). "
            "If this is a legacy full-model pickle, retry with weights_only=False "
            "(--unsafe-load on the CLI)."
        )
        raise RuntimeError(msg) from e
    if not isinstance(ckpt, dict):
        raise TypeError(f"checkpoint must be a state_dict dict, got {type(ckpt)}")
    return ckpt


def load_model_from_run(
    run_dir: Path,
    *,
    checkpoint: Path | None = None,
    device: str | None = None,
    weights_only: bool = True,
) -> tuple[PMNISTBioModel, BioModelConfig, torch.device, PMNISTCache, torch.Tensor, dict[str, Any]]:
    """Load trained V2 model, cache, permutation, and run metadata."""
    run_dir = Path(run_dir).expanduser().resolve()
    cfg, meta = load_run_config(run_dir)
    dev = resolve_device(device)
    ckpt_path = (
        Path(checkpoint).expanduser().resolve()
        if checkpoint is not None
        else run_dir / "best_model.pt"
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")

    run_id = str(meta.get("run_id", run_dir.name))
    cache_path = resolve_eval_cache_path(run_id, cfg.pixels_per_step, cfg.cache_path)
    cfg = replace(cfg, cache_path=cache_path)
    cache = load_pmnist_cache(cache_path, map_location="cpu")
    perm = load_perm_from_cache(cache_path)

    model = PMNISTBioModel.from_artifacts(cfg.cell.artifacts_dir, cfg, device=dev)
    from nn_model_biological.common.checkpoint import extract_model_state_dict, load_checkpoint_file

    ckpt_obj = load_checkpoint_file(ckpt_path, weights_only=weights_only)
    state = extract_model_state_dict(ckpt_obj)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        raise RuntimeError(
            f"Checkpoint incompatible with cell_type={cfg.cell.cell_type!r} "
            f"when loading {ckpt_path}. Re-run training for this architecture or "
            f"fix config.json cell_type."
        ) from e
    model.eval()
    return model, cfg, dev, cache, perm, meta


@torch.no_grad()
def predict_batch(
    model: nn.Module,
    u: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward on batch u [B,T,D]; return logits and softmax probs."""
    u = u.to(device)
    logits = model(u)
    probs = torch.softmax(logits, dim=1)
    return logits, probs


@torch.no_grad()
def evaluate_sequences(
    forward: Callable[[torch.Tensor], torch.Tensor],
    cache: PMNISTCache,
    *,
    device: torch.device,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_batches: int | None = None,
    split: str = "test",
) -> dict[str, float]:
    """Evaluate any (B,T,D) -> (B,C) forward on train/val/test split."""
    bs = clamp_eval_batch_size(batch_size)
    _, _, test_loader = make_loaders(cache, batch_size=bs, device=device)
    if split == "test":
        loader = test_loader
    elif split == "val":
        _, loader, _ = make_loaders(cache, batch_size=bs, device=device)
    elif split == "train":
        loader, _, _ = make_loaders(cache, batch_size=bs, device=device)
    else:
        raise ValueError(f"split must be train|val|test, got {split!r}")

    class _Wrapper(nn.Module):
        def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
            super().__init__()
            self._fn = fn

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._fn(x)

    wrapper = _Wrapper(forward).to(device)
    wrapper.eval()
    loss, acc = evaluate_loader(
        wrapper,
        loader,
        nn.CrossEntropyLoss(),
        device,
        max_batches=max_batches,
    )
    n = len(loader.dataset)
    return {"loss": float(loss), "acc": float(acc), "n": int(n), "split": split}


def evaluate_test_split(
    model: PMNISTBioModel,
    cache: PMNISTCache,
    *,
    device: torch.device,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Full test-split loss and accuracy for a V2 model."""
    out = evaluate_sequences(
        model.forward,
        cache,
        device=device,
        batch_size=batch_size,
        max_batches=max_batches,
        split="test",
    )
    return {
        "test_loss": out["loss"],
        "test_acc": out["acc"],
        "n_test": out["n"],
    }


@torch.no_grad()
def collect_predictions(
    forward: Callable[[torch.Tensor], torch.Tensor],
    cache: PMNISTCache,
    *,
    device: torch.device,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_batches: int | None = None,
    split: str = "test",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect all labels and predictions for a split."""
    bs = clamp_eval_batch_size(batch_size)
    train_loader, val_loader, test_loader = make_loaders(
        cache, batch_size=bs, device=device
    )
    if split == "test":
        loader = test_loader
    elif split == "val":
        loader = val_loader
    elif split == "train":
        loader = train_loader
    else:
        raise ValueError(f"split must be train|val|test, got {split!r}")

    all_y: list[torch.Tensor] = []
    all_pred: list[torch.Tensor] = []
    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u, y = batch_to_device(u, y, device)
        logits = forward(u)
        all_y.append(y.cpu())
        all_pred.append(logits.argmax(dim=1).cpu())
    y_cat = torch.cat(all_y, dim=0)
    pred_cat = torch.cat(all_pred, dim=0)
    return y_cat, pred_cat


def plot_confusion_matrix(
    y_true: torch.Tensor | np.ndarray,
    y_pred: torch.Tensor | np.ndarray,
    *,
    num_classes: int = 10,
    title: str = "Confusion matrix (test)",
) -> plt.Figure:
    """Plot confusion matrix heatmap."""
    from sklearn.metrics import confusion_matrix

    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    cm = confusion_matrix(yt, yp, labels=list(range(num_classes)))
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    return fig


def plot_predictions(
    u: torch.Tensor,
    y: torch.Tensor,
    perm: torch.Tensor,
    logits: torch.Tensor,
    *,
    indices: list[int] | None = None,
    cols: int = 4,
    title_prefix: str = "",
    show_raster: bool = False,
) -> plt.Figure:
    """Grid of unpermuted digits with true/pred labels."""
    n = int(u.shape[0])
    if indices is None:
        indices = list(range(min(n, cols)))
    indices = [int(i) for i in indices if 0 <= int(i) < n]
    if not indices:
        raise ValueError("no valid indices to plot")

    n_show = len(indices)
    ncols = min(cols, n_show)
    nrows = (n_show + ncols - 1) // ncols
    extra = 1 if show_raster else 0
    fig, axes = plt.subplots(
        nrows * (1 + extra),
        ncols,
        figsize=(2.2 * ncols, 2.2 * nrows * (1 + extra)),
        squeeze=False,
    )
    probs = torch.softmax(logits, dim=1)
    for pi, idx in enumerate(indices):
        row_img = pi // ncols
        col = pi % ncols
        img = sequence_to_image(u[idx], perm).numpy()
        pred = int(logits[idx].argmax().item())
        true = int(y[idx].item())
        conf = float(probs[idx, pred].item())
        ok = pred == true
        ax = axes[row_img * (1 + extra), col]
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        color = "green" if ok else "red"
        ax.set_title(
            f"{title_prefix}#{idx} true={true} pred={pred} ({conf:.2f})",
            fontsize=8,
            color=color,
        )
        ax.axis("off")
        if show_raster and nrows * (1 + extra) > row_img * (1 + extra) + 1:
            ax_r = axes[row_img * (1 + extra) + 1, col]
            raster = u[idx].reshape(-1).numpy()
            ax_r.plot(raster, linewidth=0.5)
            ax_r.set_title("perm order", fontsize=7)
            ax_r.set_xticks([])
    for ax in axes.flat:
        if not ax.has_data() and not ax.images and not ax.lines:
            ax.axis("off")
    fig.tight_layout()
    return fig


def random_test_indices(n: int, *, seed: int = 0, cache: PMNISTCache | None = None) -> list[int]:
    """Sample up to n indices from the test split."""
    if cache is None:
        raise ValueError("cache required")
    n_test = int(cache.test_u.shape[0])
    k = min(int(n), n_test)
    g = torch.Generator()
    g.manual_seed(int(seed))
    perm_idx = torch.randperm(n_test, generator=g)[:k]
    return [int(i) for i in perm_idx.tolist()]


def make_spot_check_widget(
    model: nn.Module,
    cache: PMNISTCache,
    perm: torch.Tensor,
    device: torch.device,
    *,
    n_show: int = 8,
    initial_seed: int = 0,
    button_label: str = "New random test samples",
) -> Any:
    """Interactive button: each click samples new test indices and shows predictions.

    Requires ``ipywidgets`` (see ``environment.yml``).
    """
    try:
        import ipywidgets as widgets
    except ImportError as e:
        raise ImportError(
            "ipywidgets is required for interactive spot-check; "
            "install with: conda install -c conda-forge ipywidgets"
        ) from e
    from IPython.display import clear_output, display

    state = {"click": 0}
    out = widgets.Output()

    @torch.no_grad()
    def _draw(_: Any = None) -> None:
        plt.ioff()
        with out:
            clear_output(wait=True)
            seed = int(initial_seed) + state["click"]
            state["click"] += 1
            idx = random_test_indices(n_show, seed=seed, cache=cache)
            u = cache.test_u[idx]
            y = cache.test_y[idx]
            logits, _ = predict_batch(model, u, device)
            fig = plot_predictions(
                u,
                y,
                perm,
                logits,
                indices=list(range(len(idx))),
                title_prefix=f"seed={seed} ",
            )
            plt.show()
            plt.close(fig)
            n_ok = int((logits.argmax(1) == y.to(device)).sum().item())
            print(
                f"test indices: {idx}  |  correct {n_ok}/{len(idx)} "
                f"(click again for another batch)"
            )
        plt.ion()
    btn = widgets.Button(description=button_label, button_style="info")
    btn.on_click(_draw)
    hint = widgets.HTML(
        "<span style='color:#555'>Click the button to sample a new random "
        f"batch of {n_show} test examples.</span>"
    )
    box = widgets.VBox([hint, btn, out])
    with out:
        _draw()
    return box


@torch.no_grad()
def misclassified_indices(
    forward: Callable[[torch.Tensor], torch.Tensor],
    cache: PMNISTCache,
    *,
    device: torch.device,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_n: int = 16,
    max_batches: int | None = None,
    split: str = "test",
) -> list[int]:
    """Return global dataset indices of misclassified examples (test split order)."""
    bs = clamp_eval_batch_size(batch_size)
    train_loader, val_loader, test_loader = make_loaders(
        cache, batch_size=bs, device=device
    )
    if split != "test":
        raise NotImplementedError("only test split indexing implemented")
    loader = test_loader
    wrong: list[int] = []
    offset = 0
    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u, y = batch_to_device(u, y, device)
        logits = forward(u)
        pred = logits.argmax(dim=1)
        mask = pred != y
        for local_i in mask.nonzero(as_tuple=True)[0].tolist():
            wrong.append(offset + int(local_i))
            if len(wrong) >= max_n:
                return wrong
        offset += int(y.shape[0])
    return wrong
