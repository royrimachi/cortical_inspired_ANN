# V2 experiment harness (Milestone 3)

## Methodology docs

For full V2 methodology (architecture, training flow, and rationale), start with:

- `docs/v2_methodology_index.md`
- `docs/v2_architecture.md`
- `docs/v2_mathematical_physics.md`
- `docs/v2_training_methodology.md`
- `docs/v2_design_decisions.md`

## Device contract

- **Cache tensors stay on CPU.** Always load with `load_pmnist_cache(..., map_location="cpu")`. Never load `pmnist_cache_*.pt` onto GPU.
- **Model** lives on `cuda` or `cpu` via `PMNISTV2Model.from_artifacts(..., device=...)`.
- **DataLoader:** when training on CUDA, `make_loaders(..., device=cuda_device)` sets `pin_memory=True` (CPU batches only).
- **Each step:** `u, y = batch_to_device(u, y, device)` (uses `non_blocking=True` on CUDA).

## Single run

```bash
python -m nn_model.v2.train \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --pixels-per-step 16 \
  --readout-pool last \
  --epochs 5 \
  --runs-root runs/v2_experiments \
  --device cuda
```

## Thesis production grid (Runs A–D)

`--epochs` is **required** on the grid script. Use a dedicated runs root so smoke runs stay separate.

```bash
# Pilot one run (e.g. 6 epochs)
python scripts/train_grid_v2.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --runs-root runs/v2_grid_thesis \
  --device cuda \
  --epochs 6 \
  --only A \
  --skip-run-0

# Full thesis quad (10 epochs)
python scripts/train_grid_v2.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --runs-root runs/v2_grid_thesis \
  --device cuda \
  --epochs 10 \
  --skip-run-0
```

| Run | p | lr | readout |
|-----|---|-----|---------|
| A | 16 | 1e-3 | last |
| B | 28 | 1e-3 | last |
| C | 16 | 3e-3 | last |
| D | 16 | 1e-3 | mean_tail (K=5) |

Expect tens of minutes to a few hours on GPU for the full quad, depending on `--epochs` and hardware.

## Thesis overnight grid (p=28, fail-safe, 7 runs)

Strategic exploration at **p=28** (T=28, faster epochs than p=16). Uses early stopping, memorization guards, and per-run error isolation so one failure does not abort the night.

| Run ID | LR | λ_r,z,h | Readout | τ source |
|--------|-----|---------|---------|----------|
| P28_Base | 1e-3 | 1.0 | last | builtin (20/10/15/15 ms) |
| P28_C | 3e-3 | 1.0 | last | builtin |
| P28_Mem | 1e-3 | 0.5 | last | builtin |
| P28_Stiff | 5e-4 | 2.0 | last | builtin |
| P28_Tail | 1e-3 | 1.0 | mean_tail (K=5) | builtin |
| P28_TauExt | 1e-3 | 1.0 | last | `membrane_tau_ms.json` (prod-run) |
| P28_LRmid | 5e-4 | 1.0 | last | builtin |

**Pre-flight:** `pmnist_cache_p28.pt` in artifacts; optional `brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json` (skips P28_TauExt if missing).

**Stop reasons** in `config.json`: `completed`, `early_stop_patience` (20 epochs no val gain after ep 25), `memorization_gap`, `val_collapse`, `non_finite`.

```bash
# Smoke (2 epochs, one run)
PYTHONPATH=src python scripts/train_grid_v2_thesis.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --runs-root runs/v2_grid_thesis_night_smoke \
  --device cuda --epochs 2 --only P28_Base

# Full overnight grid
bash scripts/run_thesis_night_grid.sh
# or manually:
mkdir -p runs/v2_grid_thesis_night
nohup env PYTHONPATH=src python scripts/train_grid_v2_thesis.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --runs-root runs/v2_grid_thesis_night \
  --pixels-per-step 28 --device cuda --epochs 100 \
  --tau-json ../brain_data_extraction/data/generated/prod-run/membrane_tau_ms.json \
  > runs/v2_grid_thesis_night/night.log 2>&1 &
```

**Morning checklist**

1. `runs/v2_grid_thesis_night/grid_summary.csv` — any `status=failed`?
2. `runs/v2_grid_thesis_night/grid_errors.log` — tracebacks
3. Per-run `config.json` → `stop_reason`, `best_epoch`
4. Test eval on `status=ok` runs:

```bash
# All ok runs from grid_summary.csv
python scripts/eval_thesis_grid.py --runs-root runs/v2_grid_thesis_night

# Or single run
python scripts/eval_v2_pmnist.py --run-dir runs/v2_grid_thesis_night/<EXP_...> --batch-size 128
```

Historical anchor: p=16 Run C (`runs/v2_grid_thesis_overnight/EXP_..._p16_lr0.003_poollast`, best val ~0.83 @ 50 ep) is **not** extended by this grid.

## Preproduction grid (Runs 0, A–D)

```bash
python scripts/train_grid_v2.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --runs-root runs/v2_grid \
  --device cuda \
  --epochs 3
```

- **Run 0 (gatekeeper):** fixed first 16 train samples, Adam `lr=1e-2`, run until acc ≥ target or `max_steps=2000`. Default grid pass: finite loss and acc ≥ 25%. Use `--strict-gate` for acc ≥ 90%.
- **`--skip-run-0`:** skip gatekeeper and run production runs A–D only.

## Clear overfit sanity (CUDA)

Run **before** a long thesis grid to confirm the GPU path can memorize one batch:

```bash
python scripts/overfit_v2_pmnist.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --device cuda \
  --pixels-per-step 16 \
  --batch-size 16 \
  --steps 2000 \
  --lr 1e-2 \
  --target-acc 0.95
```

Step logs print every 50 steps. Expect **PASS** (acc ≥ 95%) well before 2000 steps when CUDA is healthy.

GPU regression test: `pytest -m gpu tests/v2/test_gatekeeper_cuda.py`

## Artifacts per run

| File | Content |
|------|---------|
| `config.json` | Full hyperparameters + `best_val_acc` / `best_epoch` / `stop_reason` / `tau_ms` |
| `metrics.csv` | Per-epoch metrics; epoch 0 has **empty** train columns (val baseline only) |
| `best_model.pt` | `state_dict` at best validation accuracy |
| `best_meta.json` | Epoch and val metrics for best checkpoint |

Load metrics in pandas:

```python
import pandas as pd
df = pd.read_csv("metrics.csv", na_values=["", "nan"])
```

## Readout modes

- `last`: classify from final hidden state `h_T` (L23+L5 PC slices).
- `mean_tail`: mean of pooled readout features over the last K steps (`readout_tail_steps`, default 5).

## Evaluate a saved run

After training, load `best_model.pt` and the same p-MNIST cache (including `perm` for display) via `nn_model.v2.eval`:

```bash
python scripts/eval_v2_pmnist.py \
  --run-dir runs/v2_grid_thesis_overnight/EXP_20260520_003345_p16_lr0.003_poollast \
  --batch-size 128 \
  --confusion-out /tmp/v2_cm.png \
  --indices 0,42,99,123 \
  --plot-out /tmp/v2_preds.png
```

- **Eval batch size** defaults to **128** (inference-only; independent of training `batch_size`). Override with `--batch-size`; values above **256** are capped with a warning. Lower to 64 if you hit GPU OOM.
- **Checkpoints** are plain `state_dict` files (`weights_only=True`). Legacy full pickles: `--unsafe-load`.
- **Spot-check gallery** unpermutes sequences with Form A (`img[perm] = flat_perm`), matching `cortical_v2_prep.verify` — not `flat_perm[perm]`.

### Engineering GRU baseline (isolated)

See [`docs/artificial_gru_benchmark.md`](artificial_gru_benchmark.md) and package [`nn_model_artificial`](../src/nn_model_artificial/). Comparison notebook: [`notebooks/v2_vs_artificial_comparison.ipynb`](../notebooks/v2_vs_artificial_comparison.ipynb).

### Notebook dashboards

| Notebook | Purpose |
|----------|---------|
| [`notebooks/v2_pmnist_eval.ipynb`](../notebooks/v2_pmnist_eval.ipynb) | **Task eval only:** test loss/acc, interactive digit gallery (`make_spot_check_widget` + `ipywidgets`), confusion matrix (GRU baseline reuses this) |
| [`notebooks/v2_run_dashboard.ipynb`](../notebooks/v2_run_dashboard.ipynb) | Training curves, bin sign/strength, per-gate **W_bio** / **incW** / **W_eff**, α and trainable param count |
| [`../cortical_v2_prep/notebooks/v2_prep_review.ipynb`](../cortical_v2_prep/notebooks/v2_prep_review.ipynb) | Prep artifacts before training |

**Weight decomposition (V2):** `incW = M_dense * (λ * softplus(delta_theta) * Sigma)`. Do **not** use `effective_W() - W_bio` for plasticity plots (mask artifacts on dead synapses). Helpers: `nn_model.v2.viz`.

**Trainable count:** `count_trainable_parameters(model)` in the dashboard — use when sizing an engineering GRU control model.

**Comparison hook (Phase 2):** `evaluate_sequences`, `collect_predictions`, and `plot_confusion_matrix` accept any `(B,T,D) -> (B,10)` forward. A standard engineering GRU baseline on the same cache can reuse the notebook cells by passing `gru.forward` instead of `model.forward` — no new eval notebook required.

## Related docs

- `docs/v2_methodology_index.md`
- `docs/v2_architecture.md`
- `docs/v2_mathematical_physics.md`
- `docs/v2_training_methodology.md`
- `docs/v2_design_decisions.md`
