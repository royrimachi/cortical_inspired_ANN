# Engineering GRU baseline (`nn_model_artificial`)

Isolated package for Linus validation: parameter-matched `nn.GRU` on the same p-MNIST cache as biological V2.

## Isolation

- Code lives under [`src/nn_model_artificial/`](../src/nn_model_artificial/) — **no** imports from `nn_model_biological`.
- Biological V2 under `src/nn_model/v2/` is unchanged.
- Comparison only at repo boundary: [`scripts/compare_bio_artificial.py`](../scripts/compare_bio_artificial.py).

## Parameter matching

1. Count trainable parameters of the reference V2 run (`--reference-run-dir`).
2. Binary-search `H_gru` so `BaselineGRUModel` trainable count ≈ V2 total (~798k for prod Run C).
3. Record `reference_trainable`, `baseline_trainable`, `param_match_delta` in `config.json`.

Note: V2 forward uses sparse `M`; trainable `delta_theta` is **dense** `H×H` per gate.

## Data loader parity (metrics.csv fairness)

Artificial training uses the **same protocol** as [`nn_model_biological.common.data`](../src/nn_model/v2/data.py):

- Fixed train/val/test tensors from `pmnist_cache_p*.pt` (partitioning at prep time).
- `seed_all(spec.seed)` **once** before `make_loaders`.
- Train `DataLoader`: `shuffle=True`, `shuffle=False` for val/test, same `batch_size` / `num_workers` / `pin_memory` rule.

`config.json` stores `loader_contract` documenting seed and split sizes. Use the **same `seed` and `batch_size`** as the reference V2 run when comparing learning curves.

## Train

```bash
python scripts/train_artificial_gru_pmnist.py \
  --reference-run-dir runs/v2_grid_thesis_overnight/EXP_20260520_003345_p16_lr0.003_poollast \
  --runs-root runs/artificial_gru \
  --device cuda
```

## Eval

```bash
python scripts/eval_artificial_gru_pmnist.py \
  --run-dir runs/artificial_gru/EXP_... \
  --batch-size 128
```

## Compare (thesis table)

```bash
python scripts/compare_bio_artificial.py \
  --v2-run-dir runs/v2_grid_thesis_overnight/EXP_20260520_003345_p16_lr0.003_poollast \
  --artificial-run-dir runs/artificial_gru/EXP_...
```

Notebook: [`notebooks/bio_vs_artificial_comparison.ipynb`](../notebooks/bio_vs_artificial_comparison.ipynb).
