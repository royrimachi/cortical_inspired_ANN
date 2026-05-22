"""ICT-style trainer: multi-batch epochs, validation, checkpoints."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.optim import Adam

from nn_model.challenges.training import accuracy_from_logits, set_rnn_trainable
from nn_model.challenges.whisker_frequency.dataset import (
    build_fixed_val_set,
    sample_train_batch,
)
from nn_model.challenges.whisker_frequency.model import BioTaskModel
from nn_model.challenges.whisker_frequency.stimulus import StimulusConfig, StimulusGenerator

if TYPE_CHECKING:
    from nn_model.challenges.whisker_frequency.train_loop import WhiskerTrainConfig


@dataclass
class TrainHistory:
    epoch: list[int] = field(default_factory=list)
    stage: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    device: list[str] = field(default_factory=list)


def resolve_device(device_str: str | None) -> torch.device:
    if device_str is not None and device_str.strip():
        d = device_str.strip().lower()
        if d == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate_on_fixed_set(
    model: BioTaskModel,
    val_set,
    *,
    h0_std: float,
) -> float:
    model.eval()
    u, labels = val_set.u, val_set.labels
    b = u.shape[0]
    device = u.device
    dtype = u.dtype
    h0 = torch.randn(b, model.rnn.linear.n_total, device=device, dtype=dtype) * float(h0_std)
    logits = model(u, h0)
    return accuracy_from_logits(logits, labels)


class WhiskerTrainer:
    def __init__(self, cfg: "WhiskerTrainConfig", model: BioTaskModel) -> None:
        self.cfg = cfg
        self.model = model
        self.device = resolve_device(cfg.device)
        self.dtype = torch.float32
        self.model.to(device=self.device, dtype=self.dtype)
        stim = StimulusConfig(
            hz_class0=cfg.hz_low,
            hz_class1=cfg.hz_high,
            dt_ms=cfg.dt_ms,
            steps=cfg.steps,
        )
        self.gen = StimulusGenerator(stim)
        self.val_set = build_fixed_val_set(
            self.gen,
            n_trials=int(cfg.val_trials),
            seed=int(cfg.seed) + 50_000,
            device=self.device,
            dtype=self.dtype,
        )
        self.ce = nn.CrossEntropyLoss()
        self.opt = Adam(self.model.parameters(), lr=float(cfg.lr))
        self.hist = TrainHistory()
        self.best_val_acc = -1.0
        self.epochs_no_improve = 0

    def _train_one_batch(self, epoch_idx: int, batch_idx: int, stage: int) -> tuple[float, float]:
        self.model.train()
        base_seed = 10_000 + epoch_idx * 99_973 + batch_idx * 1_009 + stage * 31
        u, labels = sample_train_batch(
            self.gen,
            batch_size=int(self.cfg.batch_size),
            base_seed=base_seed,
            device=self.device,
            dtype=self.dtype,
        )
        b = u.shape[0]
        h0 = (
            torch.randn(b, self.model.rnn.linear.n_total, device=self.device, dtype=self.dtype)
            * float(self.cfg.h0_std)
        )
        self.opt.zero_grad(set_to_none=True)
        logits = self.model(u, h0)
        loss = self.ce(logits, labels)
        loss.backward()
        if float(self.cfg.grad_clip) > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float(self.cfg.grad_clip))
        self.opt.step()
        acc = accuracy_from_logits(logits.detach(), labels)
        return float(loss.item()), acc

    def _run_epoch(self, epoch_idx: int, stage: int) -> tuple[float, float, float]:
        t0 = time.time()
        loss_sum = 0.0
        acc_sum = 0.0
        n_batches = int(self.cfg.batches_per_epoch)
        for b in range(n_batches):
            loss, acc = self._train_one_batch(epoch_idx, b, stage)
            loss_sum += loss
            acc_sum += acc
        train_loss = loss_sum / max(n_batches, 1)
        train_acc = acc_sum / max(n_batches, 1)
        val_acc = evaluate_on_fixed_set(self.model, self.val_set, h0_std=float(self.cfg.h0_std))
        elapsed = time.time() - t0
        total_epochs = int(self.cfg.stage1_epochs) + int(self.cfg.stage2_epochs)
        print(
            f"Epoch [{epoch_idx + 1}/{total_epochs}] stage {stage} | "
            f"train_loss {train_loss:.4f} | train_acc {train_acc:.3f} | "
            f"val_acc {val_acc:.3f} | device {self.device} | {elapsed:.1f}s"
        )
        return train_loss, train_acc, val_acc

    def _maybe_save_best(self, val_acc: float) -> None:
        out = self.cfg.output_dir
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.epochs_no_improve = 0
            torch.save(self.model.state_dict(), out / "best_val_acc.pt")
        else:
            self.epochs_no_improve += 1

    def _append_history(self, epoch_idx: int, stage: int, train_loss: float, train_acc: float, val_acc: float) -> None:
        self.hist.epoch.append(epoch_idx)
        self.hist.stage.append(stage)
        self.hist.train_loss.append(train_loss)
        self.hist.train_acc.append(train_acc)
        self.hist.val_acc.append(val_acc)
        self.hist.device.append(str(self.device))

    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        patience = int(cfg.early_stop_patience)

        set_rnn_trainable(self.model.rnn, False)
        for e in range(int(cfg.stage1_epochs)):
            tl, ta, va = self._run_epoch(e, 1)
            self._append_history(e, 1, tl, ta, va)
            self._maybe_save_best(va)
            if patience > 0 and self.epochs_no_improve >= patience:
                print(f"Early stopping at epoch {e} (stage 1)")
                break

        set_rnn_trainable(self.model.rnn, True)
        self.epochs_no_improve = 0
        stage2_start = int(cfg.stage1_epochs)
        for e in range(int(cfg.stage2_epochs)):
            global_e = stage2_start + e
            if patience > 0 and self.epochs_no_improve >= patience:
                print(f"Early stopping before stage-2 epoch {e}")
                break
            tl, ta, va = self._run_epoch(global_e, 2)
            self._append_history(global_e, 2, tl, ta, va)
            self._maybe_save_best(va)
            if patience > 0 and self.epochs_no_improve >= patience:
                print(f"Early stopping at epoch {global_e} (stage 2)")
                break

        csv_path = cfg.output_dir / "whisker_freq_train.csv"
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

        torch.save(self.model.state_dict(), cfg.output_dir / "whisker_freq_model.pt")
        best_path = cfg.output_dir / "best_val_acc.pt"
        if best_path.is_file():
            self.model.load_state_dict(torch.load(best_path, map_location=self.device, weights_only=True))

        run_cfg = asdict(cfg)
        for k, v in run_cfg.items():
            if isinstance(v, Path):
                run_cfg[k] = str(v)
        run_cfg["best_val_acc"] = self.best_val_acc
        run_cfg["resolved_device"] = str(self.device)
        (cfg.output_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

        return {
            "history": self.hist,
            "csv": str(csv_path),
            "model_dir": str(cfg.output_dir),
            "model": self.model,
            "best_val_acc": self.best_val_acc,
            "device": str(self.device),
        }
