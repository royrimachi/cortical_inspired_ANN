# V2 Training Methodology

This document explains how V2 training is executed, what outputs are produced, and why the device/data contract is strict.

## Training lifecycle

Core implementation: `src/nn_model/v2/experiment.py`.

`run_experiment(...)` sequence:

1. Resolve device and seed (`seed_all`).
2. Load p-MNIST cache from CPU (`load_pmnist_cache(..., map_location="cpu")`).
3. Build model config from `RunSpec`.
4. Write `config.json` with run metadata.
5. Create model and dataloaders.
6. Compute **epoch 0 validation baseline** (no training).
7. Train/eval for epochs `1..N`.
8. Save best checkpoint on val improvement.
9. Finalize config with `best_val_acc` and `best_epoch`.

## Loop semantics

- Validation (`evaluate_loader`) runs under `@torch.no_grad()` and `model.eval()`.
- Training (`train_epoch`) runs with `model.train()`.
- Non-finite losses are detected and skipped/logged.
- Thalamic masked rows are re-clamped after optimizer step (`model.thalamus.clamp_masked_weights()`).

## Run artifacts

Per run directory contains:

- `config.json`: hyperparameters + timing + best epoch info.
- `metrics.csv`: one row per epoch; epoch 0 has empty train columns.
- `best_model.pt`: state dict at best validation accuracy.
- `best_meta.json`: val metrics at save time.

## Data and device hygiene contract

Core files:

- `src/nn_model/v2/data.py`
- `src/nn_model/v2/device.py`

Contract:

1. Cache tensors stay on CPU.
2. `make_loaders(..., device=cuda_device)` only toggles `pin_memory=True`.
3. Batch transfer happens explicitly at step time via `batch_to_device(u, y, device)`.

Reasoning:

- Pinned memory applies to host tensors only.
- Loading full cache on GPU and then pinning causes runtime errors and unnecessary memory pressure.
- Explicit H2D transfer point makes behavior deterministic and easier to debug.

## Operational recipes

All commands from repository root `TFG/PartI/nn_model`.

### Single experiment run

```bash
python -m nn_model_biological.train \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --pixels-per-step 16 \
  --readout-pool last \
  --epochs 5 \
  --runs-root runs/biological_experiments \
  --device cuda
```

### Thesis grid (A–D)

```bash
python scripts/train_grid_thesis.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --runs-root runs/v2_grid_thesis \
  --device cuda \
  --epochs 10 \
  --skip-run-0
```

Notes:

- `--epochs` is required for grid runs.
- Runs A–D intentionally vary only `p`, `lr`, and readout mode.

### Gatekeeper / overfit verification

```bash
python scripts/overfit_bio_pmnist.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --device cuda \
  --pixels-per-step 16 \
  --batch-size 16 \
  --steps 2000 \
  --lr 1e-2 \
  --target-acc 0.95
```

Gatekeeper behavior in V2:

- Fixed batch (`first 16` train samples), deterministic seed setup.
- Adam optimizer, run until target or max steps.
- Logs learning progress every `log_every`.

## Failure mode guide

| Symptom | Likely cause | Validation step |
|---|---|---|
| `cannot pin 'torch.cuda.FloatTensor'` | cache loaded on CUDA | confirm cache load path uses `map_location="cpu"` |
| mixed CPU/CUDA tensor runtime error | model/buffer on wrong device | run `assert_model_on_device` in debug/test |
| gatekeeper stalls with finite loss | insufficient steps or bad LR for current seed/hardware | increase `--steps`, check `--lr`, inspect step logs |
| no best checkpoint saved | val never exceeds epoch-0 baseline | inspect `metrics.csv` trend and training capacity |
| OOM on CUDA | batch size too large for H/T | reduce `batch_size`; verify no cache tensors moved to GPU globally |

## Related docs

- `docs/biological_methodology_index.md`
- `docs/v2_architecture.md`
- `docs/v2_mathematical_physics.md`
- `docs/v2_design_decisions.md`
- `docs/biological_experiments.md`

