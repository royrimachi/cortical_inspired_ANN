"""ICT-style trainer for p-MNIST (bio plasticity stages, capped epochs)."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from nn_model.challenges.permuted_mnist.dataset import (
    PMNISTBatch,
    build_permutation,
    load_permutation,
    make_dataloaders,
    save_permutation,
)
from nn_model.challenges.permuted_mnist.model_pmnist import PMNISTBioTaskModel
from nn_model.challenges.training import (
    accuracy_from_logits,
    apply_plasticity_stage,
    pmnist_param_groups,
)
from nn_model.challenges.whisker_frequency.trainer import TrainHistory, resolve_device

if TYPE_CHECKING:
    from nn_model.challenges.permuted_mnist.train_loop import PMNISTTrainConfig


def _initial_state(
    model: PMNISTBioTaskModel,
    batch: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    h0_std: float,
) -> torch.Tensor:
    return model.make_initial_state(batch, device=device, dtype=dtype, h0_std=float(h0_std))


@torch.no_grad()
def evaluate_loader(
    model: PMNISTBioTaskModel,
    loader: DataLoader,
    *,
    h0_std: float,
    device: torch.device,
    dtype: torch.dtype,
    max_batches: int | None = None,
) -> float:
    model.eval()
    tot = 0.0
    n = 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = _batch_to_device(batch, device, dtype)
        b = batch.u.shape[0]
        h0 = _initial_state(model, b, device=device, dtype=dtype, h0_std=h0_std)
        logits = model(batch.u, h0)
        tot += accuracy_from_logits(logits, batch.labels) * b
        n += b
    return tot / max(n, 1)


def _batch_to_device(batch: PMNISTBatch, device: torch.device, dtype: torch.dtype) -> PMNISTBatch:
    return PMNISTBatch(
        u=batch.u.to(device=device, dtype=dtype),
        labels=batch.labels.to(device=device),
    )


class PMNISTTrainer:
    def __init__(self, cfg: "PMNISTTrainConfig", model: PMNISTBioTaskModel) -> None:
        self.cfg = cfg
        self.model = model
        self.device = resolve_device(cfg.device)
        self.dtype = torch.float32
        self.model.to(device=self.device, dtype=self.dtype)

        out = cfg.output_dir
        out.mkdir(parents=True, exist_ok=True)
        perm_path = out / "perm_784.pt"
        if perm_path.is_file():
            self.perm = load_permutation(perm_path)
        else:
            self.perm = build_permutation(cfg.perm_seed)
            save_permutation(self.perm, perm_path)

        self.train_loader, self.val_loader, self.test_loader = make_dataloaders(
            root=cfg.mnist_root,
            perm=self.perm,
            pixels_per_step=int(cfg.pixels_per_step),
            batch_size=int(cfg.batch_size),
            val_size=int(cfg.val_size),
            val_seed=int(cfg.val_seed),
            max_val_samples=cfg.max_val_samples,
            num_workers=int(cfg.num_workers),
            download=bool(cfg.download_mnist),
        )
        self.ce = nn.CrossEntropyLoss()
        self.opt: Adam | None = None
        self._plasticity_tag = ""
        self.hist = TrainHistory()
        self.best_val_acc = -1.0
        self.epochs_no_improve = 0
        self.best_epoch = -1

    def _rebuild_optimizer(self, plasticity: str) -> None:
        apply_plasticity_stage(self.model, plasticity)
        groups = pmnist_param_groups(
            self.model,
            lr=float(self.cfg.lr),
            lr_blocks_scale=float(self.cfg.lr_blocks_scale),
        )
        self.opt = Adam(groups)
        self._plasticity_tag = plasticity

    def _train_one_batch(self, batch: PMNISTBatch) -> tuple[float, float]:
        assert self.opt is not None
        self.model.train()
        batch = _batch_to_device(batch, self.device, self.dtype)
        b = batch.u.shape[0]
        h0 = _initial_state(
            self.model, b, device=self.device, dtype=self.dtype, h0_std=float(self.cfg.h0_std)
        )
        self.opt.zero_grad(set_to_none=True)
        logits = self.model(batch.u, h0)
        loss = self.ce(logits, batch.labels)
        loss.backward()
        if float(self.cfg.grad_clip) > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float(self.cfg.grad_clip))
        self.opt.step()
        acc = accuracy_from_logits(logits.detach(), batch.labels)
        return float(loss.item()), acc

    def _run_epoch(self, epoch_idx: int, stage: int, plasticity: str) -> tuple[float, float, float]:
        if plasticity != self._plasticity_tag:
            self._rebuild_optimizer(plasticity)
            print(f"Optimizer rebuilt for plasticity={plasticity}")

        t0 = time.time()
        loss_sum = 0.0
        acc_sum = 0.0
        n_batches = 0
        max_tr = self.cfg.max_train_batches

        for batch in self.train_loader:
            if max_tr is not None and n_batches >= int(max_tr):
                break
            loss, acc = self._train_one_batch(batch)
            loss_sum += loss
            acc_sum += acc
            n_batches += 1

        train_loss = loss_sum / max(n_batches, 1)
        train_acc = acc_sum / max(n_batches, 1)

        val_acc = -1.0
        val_every = max(1, int(self.cfg.val_every))
        if (epoch_idx % val_every) == (val_every - 1) or epoch_idx == 0:
            val_acc = evaluate_loader(
                self.model,
                self.val_loader,
                h0_std=float(self.cfg.h0_std),
                device=self.device,
                dtype=self.dtype,
                max_batches=self.cfg.max_val_batches,
            )

        elapsed = time.time() - t0
        spb = elapsed / max(n_batches, 1)
        total_epochs = int(self.cfg.stage1_epochs) + int(self.cfg.stage2_epochs)
        val_str = f"{val_acc:.3f}" if val_acc >= 0 else "skipped"
        print(
            f"Epoch [{epoch_idx + 1}/{total_epochs}] stage {stage} plasticity={plasticity} | "
            f"train_loss {train_loss:.4f} | train_acc {train_acc:.3f} | "
            f"val_acc {val_str} | {spb:.2f}s/batch | device {self.device} | {elapsed:.1f}s"
        )
        return train_loss, train_acc, val_acc if val_acc >= 0 else train_acc

    def _maybe_save_best(self, epoch_idx: int, val_acc: float) -> None:
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.best_epoch = epoch_idx
            self.epochs_no_improve = 0
            self._write_checkpoint(epoch_idx, val_acc)
        else:
            self.epochs_no_improve += 1

    def _write_checkpoint(self, epoch_idx: int, val_acc: float) -> None:
        cfg = self.cfg
        gamma = float(self.model.effective_input_scale().detach().cpu().item())
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.opt.state_dict() if self.opt else {},
            "epoch": int(epoch_idx),
            "val_acc": float(val_acc),
            "perm_seed": int(cfg.perm_seed),
            "perm": self.perm.cpu(),
            "pixels_per_step": int(cfg.pixels_per_step),
            "input_scale": float(cfg.input_scale),
            "gamma_in": gamma,
            "plasticity": self._plasticity_tag,
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        }
        torch.save(payload, cfg.output_dir / "best_val_acc.pt")

    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        patience = int(cfg.early_stop_patience)
        mode = str(cfg.plasticity_mode)

        if mode == "full_from_start":
            s1_epochs = 0
            s2_epochs = int(cfg.stage1_epochs) + int(cfg.stage2_epochs)
            s1_plast, s2_plast = "full", "full"
        else:
            s1_epochs = int(cfg.stage1_epochs)
            s2_epochs = int(cfg.stage2_epochs)
            s1_plast, s2_plast = "thalamus", "full"

        for e in range(s1_epochs):
            tl, ta, va = self._run_epoch(e, 1, s1_plast)
            self._append_history(e, 1, tl, ta, va)
            self._maybe_save_best(e, va)
            if patience > 0 and self.epochs_no_improve >= patience:
                print(f"Early stopping at epoch {e} (stage 1 thalamus)")
                break

        self.epochs_no_improve = 0
        for e in range(s2_epochs):
            global_e = s1_epochs + e
            if patience > 0 and self.epochs_no_improve >= patience and e > 0:
                print(f"Early stopping before stage-2 epoch {e}")
                break
            tl, ta, va = self._run_epoch(global_e, 2, s2_plast)
            self._append_history(global_e, 2, tl, ta, va)
            self._maybe_save_best(global_e, va)
            if patience > 0 and self.epochs_no_improve >= patience:
                print(f"Early stopping at epoch {global_e} (stage 2 full)")
                break

        csv_path = cfg.output_dir / "pmnist_train.csv"
        with csv_path.open("w", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["epoch", "stage", "train_loss", "train_acc", "val_acc", "device"])
            for i in range(len(self.hist.train_loss)):
                w.writerow(
                    [
                        self.hist.epoch[i],
                        self.hist.stage[i],
                        self.hist.train_loss[i],
                        self.hist.train_acc[i],
                        self.hist.val_acc[i],
                        self.hist.device[i],
                    ]
                )

        best_path = cfg.output_dir / "best_val_acc.pt"
        if best_path.is_file():
            ckpt = torch.load(best_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])

        test_acc = evaluate_loader(
            self.model,
            self.test_loader,
            h0_std=float(cfg.h0_std),
            device=self.device,
            dtype=self.dtype,
            max_batches=cfg.max_test_batches,
        )
        print(f"Test accuracy (best val ckpt): {test_acc:.3f}")

        run_cfg = asdict(cfg)
        for k, v in run_cfg.items():
            if isinstance(v, Path):
                run_cfg[k] = str(v)
        run_cfg["best_val_acc"] = self.best_val_acc
        run_cfg["best_epoch"] = self.best_epoch
        run_cfg["test_acc"] = test_acc
        run_cfg["resolved_device"] = str(self.device)
        (cfg.output_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

        return {
            "history": self.hist,
            "csv": str(csv_path),
            "model_dir": str(cfg.output_dir),
            "model": self.model,
            "best_val_acc": self.best_val_acc,
            "test_acc": test_acc,
            "device": str(self.device),
        }

    def _append_history(
        self, epoch_idx: int, stage: int, train_loss: float, train_acc: float, val_acc: float
    ) -> None:
        self.hist.epoch.append(epoch_idx)
        self.hist.stage.append(stage)
        self.hist.train_loss.append(train_loss)
        self.hist.train_acc.append(train_acc)
        self.hist.val_acc.append(val_acc)
        self.hist.device.append(str(self.device))
