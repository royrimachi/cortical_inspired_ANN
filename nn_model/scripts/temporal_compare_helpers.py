#!/usr/bin/env python3
"""Prefix-through-time metrics for biological vs artificial p-MNIST runs."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nn_model_artificial.data import make_loaders as make_art_loaders
from nn_model_artificial.eval import load_model_from_run as load_art_model
from nn_model_biological.common.checkpoint import extract_model_state_dict, load_checkpoint_file
from nn_model_biological.common.data import load_pmnist_cache, make_loaders as make_bio_loaders
from nn_model_biological.common.eval import load_run_config as load_bio_run_config
from nn_model_biological.common.task_model import PMNISTBioModel

DEFAULT_CACHE = (
    Path(__file__).resolve().parents[2]
    / "cortical_v2_prep"
    / "artifacts"
    / "H512_within_fixedk_pure"
    / "pmnist_cache_p28.pt"
)

# Digits for qualitative trajectory panels (easy 1s + harder 3/8, rest spread).
TRAJECTORY_DIGIT_PRIORITY = (1, 1, 3, 8, 0, 5, 7, 2, 4, 6, 9, 5)

STRESS_PREFIX_TIMESTEPS = (14, 28)
STRESS_PCA_TIMESTEPS = (7, 14, 21, 28)
STRESS_NOISE_SIGMAS = (0.0, 0.05, 0.1, 0.2)
STRESS_DROPOUT_FRACS = (0.0, 0.1, 0.2)
SPARSITY_EPS = 1e-3

InputTransform = Callable[[torch.Tensor], torch.Tensor]


def apply_gaussian_noise(u: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return u
    return u + torch.randn_like(u) * float(sigma)


def apply_chunk_dropout(u: torch.Tensor, frac: float, *, pixels_per_step: int) -> torch.Tensor:
    """Zero random timestep chunks (each step is D=pixels_per_step)."""
    if frac <= 0:
        return u
    _b, t, d = u.shape
    if d != pixels_per_step:
        raise ValueError(f"expected D={pixels_per_step}, got {d}")
    n_drop = max(1, int(t * frac))
    out = u.clone()
    for bi in range(_b):
        idx = torch.randperm(t, device=u.device)[:n_drop]
        out[bi, idx, :] = 0.0
    return out


@dataclass
class CurveResult:
    run_id: str
    label: str
    family: str
    paradigm: str
    split: str
    timesteps: list[int]
    prefix_acc: list[float]
    step_acc: list[float]


@dataclass
class PrefixDiagnostics:
    run_id: str
    label: str
    family: str
    paradigm: str
    split: str
    timesteps: list[int]
    prefix_acc: list[float]
    mean_max_prob: list[float]
    mean_margin: list[float]
    mean_entropy: list[float]
    mean_correct_class_prob: list[float]
    flip_rate: list[float]
    per_sample_preds: np.ndarray
    per_sample_labels: np.ndarray


def _lr_variant(run_id: str) -> str:
    if run_id.endswith("_baseline"):
        return "baseline"
    m = re.search(r"_lr_(up|down)$", run_id)
    return m.group(1) if m else "other"


def display_label(row: dict[str, Any]) -> str:
    if row["paradigm"] == "artificial":
        h = row.get("hidden_size", "?")
        return f"art {row['family']} (H={h})"
    return f"bio {row['family']} ({row['lr_variant']}, lr={row['lr']})"


def discover_bio_lr_runs(
    bio_gru_root: Path,
    bio_rnn_root: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for axis_root, family in ((bio_gru_root, "gru"), (bio_rnn_root, "rnn")):
        if not axis_root.is_dir():
            continue
        for run_dir in sorted(axis_root.iterdir()):
            if not run_dir.is_dir() or not (run_dir / "best_model.pt").is_file():
                continue
            raw = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            rows.append(
                {
                    "run_id": str(raw.get("run_id", run_dir.name)),
                    "run_dir": run_dir,
                    "family": family,
                    "paradigm": "biological",
                    "cell_type": raw.get("cell_type", ""),
                    "lr_variant": _lr_variant(str(raw.get("run_id", run_dir.name))),
                    "lr": raw.get("lr"),
                    "best_val_acc": raw.get("best_val_acc"),
                    "finished": bool(raw.get("finished_at") and raw.get("stop_reason")),
                }
            )
    return rows


def build_art_run_rows(art_run_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in art_run_specs:
        run_dir = Path(spec["run_dir"])
        raw = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        rows.append(
            {
                **spec,
                "run_dir": run_dir,
                "cell_type": raw.get("model_type", ""),
                "lr_variant": "C_full_approx",
                "lr": raw.get("lr"),
                "best_val_acc": raw.get("best_val_acc"),
                "hidden_size": raw.get("hidden_size"),
                "finished": bool(raw.get("finished_at")),
            }
        )
    return rows


def _remap_bio_paths(raw: dict[str, Any], cache_path: Path) -> tuple:
    prep = cache_path.parent.parent
    s = str(raw["cell"]["artifacts_dir"])
    if "andreu-cuina" in s:
        s = str(prep / "H512_within_fixedk_pure")
    artifacts_dir = Path(s).resolve()
    return (
        tuple(raw.get("readout_bins", ("L6_PC", "L5_PC"))),
        tuple(raw.get("thalamic_targets", raw.get("input_bins", ("L4_PC", "L6_PC")))),
        artifacts_dir,
    )


def load_bio_model(run_dir: Path, *, cache_path: Path, device: str) -> tuple[PMNISTBioModel, torch.device]:
    cfg, raw = load_bio_run_config(run_dir)
    readout_bins, thalamic_targets, artifacts_dir = _remap_bio_paths(raw, cache_path)
    cfg = dc_replace(
        cfg,
        cell=dc_replace(cfg.cell, artifacts_dir=artifacts_dir),
        cache_path=cache_path,
        readout_bins=readout_bins,
        thalamic_targets=thalamic_targets,
    )
    dev = torch.device(device)
    model = PMNISTBioModel.from_artifacts(artifacts_dir, cfg, device=dev)
    state = extract_model_state_dict(
        load_checkpoint_file(run_dir / "best_model.pt", weights_only=True)
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, dev


@torch.no_grad()
def _bio_step_logits(model: PMNISTBioModel, x: torch.Tensor) -> torch.Tensor:
    drives = model.thalamus(x)
    b, t_len, _ = drives.shape
    h = model.initial_state(b, device=x.device, dtype=x.dtype)
    out = []
    for t in range(t_len):
        h = model.cell(h, drives[:, t, :])
        out.append(model.readout(h))
    return torch.stack(out, dim=1)


@torch.no_grad()
def _bio_prefix_logits(model: PMNISTBioModel, x: torch.Tensor) -> torch.Tensor:
    _, t_len, _ = x.shape
    return torch.stack([model(x[:, : t + 1, :]) for t in range(t_len)], dim=1)


@torch.no_grad()
def _art_step_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    z = model.input_proj(x)
    out, _ = model.core(z)
    _, t_len, _ = out.shape
    return torch.stack([model.readout(out[:, t, :]) for t in range(t_len)], dim=1)


@torch.no_grad()
def _art_prefix_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    _, t_len, _ = x.shape
    return torch.stack([model(x[:, : t + 1, :]) for t in range(t_len)], dim=1)


@torch.no_grad()
def _bio_hidden_at_timesteps(model: PMNISTBioModel, x: torch.Tensor, timesteps: tuple[int, ...]) -> torch.Tensor:
    """Return hidden states [B, len(timesteps), H] at 1-indexed timesteps."""
    drives = model.thalamus(x)
    _b, t_len, _ = drives.shape
    want = set(timesteps)
    h = model.initial_state(_b, device=x.device, dtype=x.dtype)
    chunks: list[torch.Tensor] = []
    order: list[int] = []
    for t in range(t_len):
        h = model.cell(h, drives[:, t, :])
        step = t + 1
        if step in want:
            chunks.append(h.unsqueeze(1))
            order.append(step)
    if order != list(timesteps):
        raise ValueError(f"timesteps {timesteps} not all reached in sequence len {t_len}")
    return torch.cat(chunks, dim=1)


@torch.no_grad()
def _art_hidden_at_timesteps(model: nn.Module, x: torch.Tensor, timesteps: tuple[int, ...]) -> torch.Tensor:
    """Return core outputs [B, len(timesteps), H] at 1-indexed timesteps."""
    z = model.input_proj(x)
    out, _ = model.core(z)
    idx = [t - 1 for t in timesteps]
    return out[:, idx, :]


def sparsity_stats(hidden: torch.Tensor, *, eps: float = SPARSITY_EPS) -> dict[str, float]:
    """Batch-mean sparsity metrics from hidden [B, H]."""
    h = hidden.detach().float()
    active_frac = (h.abs() > eps).float().mean(dim=1)
    l1 = h.abs().mean(dim=1)
    h2 = (h * h).sum(dim=1).clamp_min(1e-12)
    h4 = (h * h * h * h).sum(dim=1).clamp_min(1e-12)
    participation = (h2 * h2) / h4
    return {
        "active_frac": float(active_frac.mean().item()),
        "mean_l1": float(l1.mean().item()),
        "participation_ratio": float(participation.mean().item()),
    }


def _load_model_and_loader(
    row: dict[str, Any],
    *,
    cache_path: Path,
    split: str,
    batch_size: int,
    device: str,
) -> tuple[nn.Module, torch.device, Any, int, Any, Any]:
    cache = load_pmnist_cache(cache_path, map_location="cpu")
    dev = torch.device(device)
    if row["paradigm"] == "biological":
        model, dev = load_bio_model(Path(row["run_dir"]), cache_path=cache_path, device=device)
        _tr, val_loader, test_loader = make_bio_loaders(
            cache, batch_size=batch_size, device=dev, seed=0
        )
        step_fn, pref_fn = _bio_step_logits, _bio_prefix_logits
    else:
        model, _cfg, dev, _cache, _meta = load_art_model(row["run_dir"], device=device)
        _tr, val_loader, test_loader = make_art_loaders(cache, batch_size=batch_size, device=dev)
        step_fn, pref_fn = _art_step_logits, _art_prefix_logits
    loader = val_loader if split == "val" else test_loader
    return model, dev, loader, cache.seq_len, step_fn, pref_fn


@torch.no_grad()
def eval_temporal_curve(
    row: dict[str, Any],
    *,
    cache_path: Path = DEFAULT_CACHE,
    split: str = "val",
    batch_size: int = 128,
    max_batches: int | None = None,
    device: str = "cuda",
    transform: InputTransform | None = None,
) -> CurveResult:
    model, dev, loader, t_len, step_fn, pref_fn = _load_model_and_loader(
        row, cache_path=cache_path, split=split, batch_size=batch_size, device=device
    )
    prefix_correct = torch.zeros(t_len, dtype=torch.long)
    step_correct = torch.zeros(t_len, dtype=torch.long)
    n_total = 0

    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u = u.to(dev)
        if transform is not None:
            u = transform(u)
        y = y.to(dev)
        step_logits = step_fn(model, u)
        pref_logits = pref_fn(model, u)
        y2 = y.view(-1, 1).expand(-1, t_len)
        step_correct += (step_logits.argmax(2) == y2).sum(0).cpu()
        prefix_correct += (pref_logits.argmax(2) == y2).sum(0).cpu()
        n_total += y.shape[0]

    if n_total == 0:
        raise RuntimeError(f"No samples evaluated: {row['run_id']}")

    label = display_label(row)
    return CurveResult(
        run_id=row["run_id"],
        label=label,
        family=row["family"],
        paradigm=row["paradigm"],
        split=split,
        timesteps=list(range(1, t_len + 1)),
        prefix_acc=(prefix_correct.float() / n_total).tolist(),
        step_acc=(step_correct.float() / n_total).tolist(),
    )


def _prob_stats(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sample stats from logits [B, C]."""
    probs = F.softmax(logits, dim=1)
    max_prob, _ = probs.max(dim=1)
    top2 = torch.topk(probs, k=2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]
    entropy = -(probs * (probs.clamp_min(1e-12).log())).sum(dim=1)
    return probs, max_prob, margin, entropy


@torch.no_grad()
def eval_prefix_diagnostics(
    row: dict[str, Any],
    *,
    cache_path: Path = DEFAULT_CACHE,
    split: str = "val",
    batch_size: int = 128,
    max_batches: int | None = None,
    device: str = "cuda",
    store_per_sample: bool = True,
    transform: InputTransform | None = None,
) -> PrefixDiagnostics:
    """Prefix-only extended metrics; optional full val prediction matrix [N, T]."""
    model, dev, loader, t_len, _step_fn, pref_fn = _load_model_and_loader(
        row, cache_path=cache_path, split=split, batch_size=batch_size, device=device
    )

    n_correct = torch.zeros(t_len, dtype=torch.long)
    sum_max_prob = torch.zeros(t_len, dtype=torch.float64)
    sum_margin = torch.zeros(t_len, dtype=torch.float64)
    sum_entropy = torch.zeros(t_len, dtype=torch.float64)
    sum_correct_prob = torch.zeros(t_len, dtype=torch.float64)
    n_flip = torch.zeros(t_len, dtype=torch.long)
    n_flip_denom = torch.zeros(t_len, dtype=torch.long)
    n_total = 0

    pred_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []

    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u = u.to(dev)
        if transform is not None:
            u = transform(u)
        y = y.to(dev)
        b = y.shape[0]
        pref_logits = pref_fn(model, u)
        preds = pref_logits.argmax(dim=2)

        for t in range(t_len):
            logits_t = pref_logits[:, t, :]
            probs, max_prob, margin, entropy = _prob_stats(logits_t)
            pred_t = preds[:, t]
            correct_t = pred_t == y

            n_correct[t] += correct_t.sum().cpu()
            sum_max_prob[t] += max_prob.double().sum().cpu()
            sum_margin[t] += margin.double().sum().cpu()
            sum_entropy[t] += entropy.double().sum().cpu()
            idx = y.long()
            sum_correct_prob[t] += probs[torch.arange(b, device=probs.device), idx].double().sum().cpu()

            if t > 0:
                flipped = pred_t != preds[:, t - 1]
                n_flip[t] += flipped.sum().cpu()
                n_flip_denom[t] += b

        if store_per_sample:
            pred_chunks.append(preds.cpu().numpy().astype(np.int16))
            label_chunks.append(y.cpu().numpy().astype(np.int16))

        n_total += b

    if n_total == 0:
        raise RuntimeError(f"No samples evaluated: {row['run_id']}")

    inv_n = 1.0 / float(n_total)
    flip_rate: list[float] = []
    for t in range(t_len):
        if t == 0:
            flip_rate.append(float("nan"))
        elif n_flip_denom[t] == 0:
            flip_rate.append(float("nan"))
        else:
            flip_rate.append(n_flip[t].item() / float(n_flip_denom[t]))

    per_sample_preds = (
        np.concatenate(pred_chunks, axis=0) if store_per_sample and pred_chunks else np.empty((0, t_len))
    )
    per_sample_labels = (
        np.concatenate(label_chunks, axis=0) if store_per_sample and label_chunks else np.empty((0,))
    )

    return PrefixDiagnostics(
        run_id=row["run_id"],
        label=display_label(row),
        family=row["family"],
        paradigm=row["paradigm"],
        split=split,
        timesteps=list(range(1, t_len + 1)),
        prefix_acc=(n_correct.float() * inv_n).tolist(),
        mean_max_prob=(sum_max_prob * inv_n).tolist(),
        mean_margin=(sum_margin * inv_n).tolist(),
        mean_entropy=(sum_entropy * inv_n).tolist(),
        mean_correct_class_prob=(sum_correct_prob * inv_n).tolist(),
        flip_rate=flip_rate,
        per_sample_preds=per_sample_preds,
        per_sample_labels=per_sample_labels,
    )


def prefix_delta_accuracy(diag: PrefixDiagnostics) -> list[float]:
    acc = diag.prefix_acc
    return [acc[0]] + [acc[i] - acc[i - 1] for i in range(1, len(acc))]


def time_to_threshold(diag: PrefixDiagnostics, thresholds: tuple[float, ...] = (0.5, 0.8, 0.9)) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for thr in thresholds:
        key = f"t_at_{int(thr * 100)}pct"
        hit = next((t for t, a in zip(diag.timesteps, diag.prefix_acc) if a >= thr), None)
        out[key] = hit
    return out


def earliest_correct_timestep(preds: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """First timestep (1-indexed) with correct prefix pred; 0 if never correct."""
    n, t_len = preds.shape
    earliest = np.zeros(n, dtype=np.int16)
    for i in range(n):
        hits = np.where(preds[i] == labels[i])[0]
        earliest[i] = int(hits[0] + 1) if hits.size else 0
    return earliest


def select_trajectory_example_indices(
    labels: np.ndarray,
    *,
    n_examples: int = 12,
    seed: int = 42,
    digit_priority: tuple[int, ...] = TRAJECTORY_DIGIT_PRIORITY,
) -> np.ndarray:
    """Pick fixed val indices with digit variety (reproducible)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.int64)
    by_digit: dict[int, list[int]] = {d: [] for d in range(10)}
    for idx, lab in enumerate(labels):
        by_digit[int(lab)].append(idx)

    chosen: list[int] = []
    used: set[int] = set()
    for digit in digit_priority:
        if len(chosen) >= n_examples:
            break
        pool = [i for i in by_digit.get(int(digit), []) if i not in used]
        if not pool:
            continue
        pick = int(rng.choice(pool))
        chosen.append(pick)
        used.add(pick)

    if len(chosen) < n_examples:
        rest = [i for i in range(len(labels)) if i not in used]
        rng.shuffle(rest)
        for idx in rest:
            if len(chosen) >= n_examples:
                break
            chosen.append(idx)

    return np.array(chosen[:n_examples], dtype=np.int64)


def confusion_at_timestep(preds: np.ndarray, labels: np.ndarray, t_index: int) -> np.ndarray:
    """10x10 confusion matrix at zero-based timestep index."""
    cm = np.zeros((10, 10), dtype=np.int64)
    p = preds[:, t_index]
    for yt, yp in zip(labels, p):
        cm[int(yt), int(yp)] += 1
    return cm


def diagnostics_to_frames(diag: PrefixDiagnostics) -> dict[str, Any]:
    """Long-format DataFrames as plain dicts for CSV export."""
    base = {
        "run_id": diag.run_id,
        "label": diag.label,
        "family": diag.family,
        "paradigm": diag.paradigm,
        "split": diag.split,
    }
    rows_acc = []
    rows_conf = []
    rows_flip = []
    delta = prefix_delta_accuracy(diag)
    for i, t in enumerate(diag.timesteps):
        rows_acc.append({**base, "timestep": t, "prefix_acc": diag.prefix_acc[i], "prefix_delta_acc": delta[i]})
        rows_conf.append(
            {
                **base,
                "timestep": t,
                "mean_max_prob": diag.mean_max_prob[i],
                "mean_margin": diag.mean_margin[i],
                "mean_entropy": diag.mean_entropy[i],
                "mean_correct_class_prob": diag.mean_correct_class_prob[i],
            }
        )
        rows_flip.append({**base, "timestep": t, "flip_rate": diag.flip_rate[i]})
    return {"accuracy": rows_acc, "confidence": rows_conf, "flip": rows_flip}


def select_stratified_indices(
    labels: np.ndarray,
    *,
    n_samples: int = 100,
    seed: int = 42,
) -> np.ndarray:
    """Roughly equal per-digit val indices (reproducible)."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.int64)
    per_digit = max(1, n_samples // 10)
    chosen: list[int] = []
    by_digit: dict[int, list[int]] = {d: [] for d in range(10)}
    for idx, lab in enumerate(labels):
        by_digit[int(lab)].append(idx)
    for d in range(10):
        pool = by_digit[d]
        if not pool:
            continue
        k = min(per_digit, len(pool))
        picks = rng.choice(pool, size=k, replace=False)
        chosen.extend(int(i) for i in picks)
    if len(chosen) < n_samples:
        rest = [i for i in range(len(labels)) if i not in set(chosen)]
        rng.shuffle(rest)
        for idx in rest:
            if len(chosen) >= n_samples:
                break
            chosen.append(idx)
    return np.array(chosen[:n_samples], dtype=np.int64)


@torch.no_grad()
def eval_prefix_at_timesteps(
    row: dict[str, Any],
    *,
    timesteps: tuple[int, ...] = STRESS_PREFIX_TIMESTEPS,
    cache_path: Path = DEFAULT_CACHE,
    split: str = "val",
    batch_size: int = 128,
    max_batches: int | None = None,
    device: str = "cuda",
    transform: InputTransform | None = None,
) -> dict[str, Any]:
    """Prefix accuracy at selected timesteps only (cheaper for stress sweeps)."""
    model, dev, loader, t_len, _step_fn, pref_fn = _load_model_and_loader(
        row, cache_path=cache_path, split=split, batch_size=batch_size, device=device
    )
    t_idx = [t - 1 for t in timesteps]
    n_correct = torch.zeros(len(timesteps), dtype=torch.long)
    n_total = 0
    for bi, (u, y) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        u = u.to(dev)
        if transform is not None:
            u = transform(u)
        y = y.to(dev)
        pref_logits = pref_fn(model, u)
        preds = pref_logits.argmax(dim=2)
        for j, ti in enumerate(t_idx):
            n_correct[j] += (preds[:, ti] == y).sum().cpu()
        n_total += y.shape[0]
    if n_total == 0:
        raise RuntimeError(f"No samples: {row['run_id']}")
    acc = (n_correct.float() / n_total).tolist()
    return {
        "run_id": row["run_id"],
        "label": display_label(row),
        "family": row["family"],
        "paradigm": row["paradigm"],
        "split": split,
        "n_val": n_total,
        "timesteps": list(timesteps),
        "prefix_acc": acc,
    }


@torch.no_grad()
def eval_hidden_geometry_and_sparsity(
    row: dict[str, Any],
    *,
    sample_indices: np.ndarray,
    timesteps: tuple[int, ...] = STRESS_PCA_TIMESTEPS,
    cache_path: Path = DEFAULT_CACHE,
    split: str = "val",
    batch_size: int = 128,
    device: str = "cuda",
    transform: InputTransform | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """PCA silhouette + sparsity on stratified val subset (full val pass, filter indices)."""
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    model, dev, loader, t_len, _step_fn, _pref_fn = _load_model_and_loader(
        row, cache_path=cache_path, split=split, batch_size=batch_size, device=device
    )
    want = set(int(i) for i in sample_indices)
    if row["paradigm"] == "biological":
        hidden_fn = _bio_hidden_at_timesteps
    else:
        hidden_fn = _art_hidden_at_timesteps

    h_chunks: dict[int, list[np.ndarray]] = {t: [] for t in timesteps}
    y_chunks: list[np.ndarray] = []
    sparsity_rows: list[dict[str, Any]] = []
    global_idx = 0

    for u, y in loader:
        u = u.to(dev)
        if transform is not None:
            u = transform(u)
        y = y.to(dev)
        b = y.shape[0]
        h_bt = hidden_fn(model, u, timesteps)  # [B, T', H]
        for j, t in enumerate(timesteps):
            h_t = h_bt[:, j, :]
            sp = sparsity_stats(h_t)
            sparsity_rows.append(
                {
                    "timestep": t,
                    "active_frac": sp["active_frac"],
                    "mean_l1": sp["mean_l1"],
                    "participation_ratio": sp["participation_ratio"],
                }
            )
            for bi in range(b):
                gi = global_idx + bi
                if gi in want:
                    h_chunks[t].append(h_t[bi].cpu().numpy())
        batch_keep = [bi for bi in range(b) if (global_idx + bi) in want]
        if batch_keep:
            y_chunks.append(y[batch_keep].cpu().numpy())
        global_idx += b

    labels = np.concatenate(y_chunks, axis=0) if y_chunks else np.empty(0, dtype=np.int64)
    pca_rows: list[dict[str, Any]] = []
    for t in timesteps:
        h_arr = np.stack(h_chunks[t], axis=0) if h_chunks[t] else np.empty((0, 1))
        sil = float("nan")
        if h_arr.shape[0] >= 20 and len(np.unique(labels)) > 1:
            pca = PCA(n_components=2, random_state=seed)
            z = pca.fit_transform(h_arr)
            sil = float(silhouette_score(z, labels))
        pca_rows.append({"timestep": t, "silhouette_pca2": sil, "n_samples": int(h_arr.shape[0])})

    sparsity_by_t: dict[int, dict[str, float]] = {}
    for t in timesteps:
        vals = [r for r in sparsity_rows if r["timestep"] == t]
        if not vals:
            continue
        sparsity_by_t[t] = {
            k: float(np.mean([v[k] for v in vals]))
            for k in ("active_frac", "mean_l1", "participation_ratio")
        }

    return {
        "run_id": row["run_id"],
        "label": display_label(row),
        "family": row["family"],
        "paradigm": row["paradigm"],
        "pca": pca_rows,
        "sparsity": sparsity_by_t,
        "labels": labels,
        "hidden_dim": int(h_arr.shape[1]) if h_chunks[timesteps[0]] else 0,
    }
