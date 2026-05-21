# Permuted sequential MNIST (p-MNIST)

Bio-constrained causal MNIST on `PMNISTBioTaskModel` (optimized for sequential learning).

## Quick start

```bash
conda activate parti_nn
cd PartI/nn_model
export PYTHONPATH=src

# Dev epoch (minutes on GPU)
python scripts/train_challenge_permuted_mnist.py \
  --csv tests/fixtures/toy_blueprint.csv \
  --output-dir runs/pmnist_dev \
  --n-per-bin 2 --max-train-batches 50 --max-val-samples 500

# Prod (after G1/G2 pass)
python scripts/train_challenge_permuted_mnist.py \
  --csv ../brain_data_extraction/data/generated/prod-run/biological_blueprint.csv \
  --output-dir runs/pmnist_bio \
  --n-per-bin-mode biological \
  --dynamics-preset pmnist_learning \
  --readout-pool last --h0-std 0 \
  --stage1-epochs 3 --stage2-epochs 20 \
  --pixels-per-step 4
```

## Defaults (vs whisker)

| Setting | p-MNIST default |
|---------|-----------------|
| `readout_pool` | `last` |
| `h0_std` | `0` |
| `stage1_epochs` | `0` (optional thalamus warm-start: `3`) |
| Plasticity | `thalamus_then_recurrence` |
| `dynamics_preset` | `pmnist_learning` |
| Leak | off |

## Gate G0 (sklearn)

Permutation does **not** affect flat logistic regression. High val acc only validates the pipeline; the RNN must match it **causally**.

```bash
python scripts/sanity_pmnist_g0.py
```

## Gates

| Gate | Command |
|------|---------|
| G0 | `sanity_pmnist_g0.py` — val > 85% |
| G1 | `sanity_pmnist_overfit.py` — single batch ≥ 95% |
| G2 | capped train — val > 20% in few epochs |
| G3 | full train — val ≥ 70%+ |

## CLI highlights

- `--plasticity-mode thalamus_then_recurrence` / `full_from_start`
- `--weight-mode conductance` / `masked_residual`
- `--max-train-batches`, `--max-val-samples`, `--max-val-batches` — fast iteration
- `--compile` — optional `torch.compile`
- `--no-learnable-gain` — fix `gamma_in`

## Artifacts

`perm_784.pt`, `best_val_acc.pt`, `run_config.json`, `pmnist_train.csv`

Model doc: [`../../../docs/permuted_mnist_model.md`](../../../docs/permuted_mnist_model.md)
