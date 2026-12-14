"""Clean and stress evaluation for benchmark suites."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import torch

from nn_model.benchmark.protocol import BenchmarkProtocol
from nn_model.input_augment import apply_gaussian_noise, apply_packet_silence

Family = Literal["cortical", "gru", "rnn"]

_apply_gaussian_noise = apply_gaussian_noise
_apply_chunk_dropout = apply_packet_silence


def _truncate_sequence(u: torch.Tensor, frac: float) -> torch.Tensor:
    if frac >= 1.0:
        return u
    t_keep = max(1, int(u.shape[1] * frac))
    return u[:, :t_keep, :].contiguous()


@torch.no_grad()
def _eval_artificial(
    run_dir: Path,
    cache,
    *,
    device: torch.device,
    batch_size: int,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    import torch.nn as nn
    from nn_model_artificial.data import make_loaders
    from nn_model_artificial.eval import load_model_from_run

    model, _cfg, dev, cache2, _meta = load_model_from_run(run_dir, device=device)
    _train, _val, test_loader = make_loaders(cache2, batch_size=batch_size, device=dev)

    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    criterion = nn.CrossEntropyLoss()
    for bi, (u, y) in enumerate(test_loader):
        if max_batches is not None and bi >= max_batches:
            break
        u = u.to(dev)
        y = y.to(dev)
        if transform is not None:
            u = transform(u)
        logits = model(u)
        loss = criterion(logits, y)
        bs = int(y.shape[0])
        acc = float((logits.argmax(1) == y).float().mean().item())
        total_loss += float(loss.item()) * bs
        total_acc += acc * bs
        n += bs
    return {"test_loss": total_loss / max(n, 1), "test_acc": total_acc / max(n, 1), "n": n}


@torch.no_grad()
def _eval_cortical(
    run_dir: Path,
    cache,
    *,
    device: torch.device,
    batch_size: int,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    import torch.nn as nn
    from nn_model_biological.common.data import batch_to_device, make_loaders
    from nn_model_biological.common.eval import load_model_from_run

    model, _cfg, dev, cache2, _perm, _meta = load_model_from_run(run_dir, device=device)
    _train, _val, test_loader = make_loaders(cache2, batch_size=batch_size, device=dev)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for bi, (u, y) in enumerate(test_loader):
        if max_batches is not None and bi >= max_batches:
            break
        u, y = batch_to_device(u, y, dev)
        if transform is not None:
            u = transform(u)
        logits = model(u)
        loss = criterion(logits, y)
        bs = int(y.shape[0])
        acc = float((logits.argmax(1) == y).float().mean().item())
        total_loss += float(loss.item()) * bs
        total_acc += acc * bs
        n += bs
    return {"test_loss": total_loss / max(n, 1), "test_acc": total_acc / max(n, 1), "n": n}


def _load_metrics_best(run_dir: Path) -> dict[str, float]:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if (run_dir / "best_meta.json").is_file():
        meta = json.loads((run_dir / "best_meta.json").read_text(encoding="utf-8"))
        return {
            "best_val_acc": float(meta.get("val_acc", cfg.get("best_val_acc", 0))),
            "best_epoch": int(meta.get("epoch", cfg.get("best_epoch", 0))),
        }
    return {
        "best_val_acc": float(cfg.get("best_val_acc", 0)),
        "best_epoch": int(cfg.get("best_epoch", 0)),
    }


def run_eval_suite(
    suite_dir: Path,
    protocol: BenchmarkProtocol,
    *,
    max_batches: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (eval_clean, eval_stress) dicts."""
    suite_dir = Path(suite_dir).resolve()
    manifest = json.loads((suite_dir / "manifest.json").read_text(encoding="utf-8"))
    family_runs: dict[str, str] = manifest["family_runs"]
    p = int(manifest.get("pixels_per_step", protocol.pixels_per_step))

    cortical_dir = Path(family_runs["cortical"])
    ref_cfg = json.loads((cortical_dir / "config.json").read_text(encoding="utf-8"))
    cache_path = Path(ref_cfg["cache_path"]).resolve()
    batch_size = int(ref_cfg.get("batch_size", 64))

    from nn_model_biological.common.data import load_pmnist_cache
    from nn_model_biological.common.device import resolve_device

    dev = resolve_device(protocol.device)
    dev_arg: str | None = str(dev) if dev is not None else None
    cache = load_pmnist_cache(cache_path, map_location="cpu")

    eval_clean: dict[str, Any] = {"families": {}}
    for fam, rdir in family_runs.items():
        rpath = Path(rdir)
        metrics = _load_metrics_best(rpath)
        if not (rpath / "best_model.pt").is_file():
            eval_clean["families"][fam] = {
                **metrics,
                "test_acc": None,
                "test_loss": None,
                "error": "missing best_model.pt",
            }
            continue
        if fam == "cortical":
            test = _eval_cortical(
                rpath, cache, device=dev_arg, batch_size=batch_size, max_batches=max_batches
            )
        else:
            test = _eval_artificial(
                rpath, cache, device=dev_arg, batch_size=batch_size, max_batches=max_batches
            )
        eval_clean["families"][fam] = {**metrics, **test}

    eval_stress: dict[str, Any] = {"conditions": []}
    stress = protocol.stress

    for sigma in stress.noise_sigmas:
        cond = {"type": "noise", "sigma": sigma, "families": {}}
        for fam, rdir in family_runs.items():
            rpath = Path(rdir)
            if not (rpath / "best_model.pt").is_file():
                continue

            def tr(u, s=sigma):
                return _apply_gaussian_noise(u, s)

            if fam == "cortical":
                cond["families"][fam] = _eval_cortical(
                    rpath,
                    cache,
                    device=dev_arg,
                    batch_size=batch_size,
                    transform=tr,
                    max_batches=max_batches,
                )
            else:
                cond["families"][fam] = _eval_artificial(
                    rpath,
                    cache,
                    device=dev_arg,
                    batch_size=batch_size,
                    transform=tr,
                    max_batches=max_batches,
                )
        eval_stress["conditions"].append(cond)

    for frac in stress.chunk_dropout_fracs:
        if frac <= 0:
            continue
        cond = {"type": "chunk_dropout", "frac": frac, "families": {}}
        for fam, rdir in family_runs.items():
            rpath = Path(rdir)
            if not (rpath / "best_model.pt").is_file():
                continue

            def tr(u, f=frac, ps=p):
                return _apply_chunk_dropout(u, f, pixels_per_step=ps)

            if fam == "cortical":
                cond["families"][fam] = _eval_cortical(
                    rpath,
                    cache,
                    device=dev_arg,
                    batch_size=batch_size,
                    transform=tr,
                    max_batches=max_batches,
                )
            else:
                cond["families"][fam] = _eval_artificial(
                    rpath,
                    cache,
                    device=dev_arg,
                    batch_size=batch_size,
                    transform=tr,
                    max_batches=max_batches,
                )
        eval_stress["conditions"].append(cond)

    for frac in stress.truncated_fractions:
        if frac >= 1.0:
            continue
        cond = {"type": "truncated", "frac": frac, "families": {}}
        for fam, rdir in family_runs.items():
            rpath = Path(rdir)
            if not (rpath / "best_model.pt").is_file():
                continue

            def tr(u, f=frac):
                return _truncate_sequence(u, f)

            if fam == "cortical":
                cond["families"][fam] = _eval_cortical(
                    rpath,
                    cache,
                    device=dev_arg,
                    batch_size=batch_size,
                    transform=tr,
                    max_batches=max_batches,
                )
            else:
                cond["families"][fam] = _eval_artificial(
                    rpath,
                    cache,
                    device=dev_arg,
                    batch_size=batch_size,
                    transform=tr,
                    max_batches=max_batches,
                )
        eval_stress["conditions"].append(cond)

    if stress.perm_ood_cache_path:
        ood_path = Path(stress.perm_ood_cache_path).expanduser().resolve()
        if ood_path.is_file():
            ood_cache = load_pmnist_cache(ood_path, map_location="cpu")
            cond = {"type": "perm_ood", "cache": str(ood_path), "families": {}}
            for fam, rdir in family_runs.items():
                rpath = Path(rdir)
                if not (rpath / "best_model.pt").is_file():
                    continue
                if fam == "cortical":
                    cond["families"][fam] = _eval_cortical(
                        rpath,
                        ood_cache,
                        device=dev_arg,
                        batch_size=batch_size,
                        max_batches=max_batches,
                    )
                else:
                    cond["families"][fam] = _eval_artificial(
                        rpath,
                        ood_cache,
                        device=dev_arg,
                        batch_size=batch_size,
                        max_batches=max_batches,
                    )
            eval_stress["conditions"].append(cond)

    (suite_dir / "eval_clean.json").write_text(json.dumps(eval_clean, indent=2), encoding="utf-8")
    (suite_dir / "eval_stress.json").write_text(json.dumps(eval_stress, indent=2), encoding="utf-8")
    return eval_clean, eval_stress
