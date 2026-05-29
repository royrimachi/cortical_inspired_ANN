# Fashion-MNIST H512 p=28 baselines

Same cortical connectivity as MNIST (`H512_within_fixedk_pure`), **same** `perm_784.pt`, separate cache file.

## Build cache (required before training)

```bash
cd PartI/cortical_v2_prep
conda activate parti_nn
PYTHONPATH=src python -m cortical_v2_prep --config configs/h512_fashion_p28.yaml \
  build_mnist_cache \
  --dataset fashion_mnist \
  --pixels-per-step 28 \
  --reuse-perm artifacts/H512_within_fixedk_pure/perm_784.pt
```

`--reuse-perm` is **mandatory** for `fashion_mnist` (hard error if missing or file not found).

Output: `artifacts/H512_within_fixedk_pure/pfashion_mnist_cache_p28.pt`

## Regenerate manifest

```bash
cd PartI/nn_model
python grids/fashion_h512/build_fashion_manifest.py
```

## Train (4 runs: 2 bio + 2 art B-match)

```bash
cd PartI/nn_model
conda activate parti_nn
python scripts/train_grid_manifest.py \
  --manifest grids/fashion_h512/manifest.json \
  --grid-dir runs/grids/fashion_h512
```

Runs land under `runs/biological/.../p28/fashion/baseline/` and `runs/artificial/.../p28/fashion/{B}/`.

### Retrain biological only (Fashion cache)

Early bio Fashion runs may have trained on `pmnist_cache_p28.pt` due to a fixed bug in `run_experiment` (ignored manifest `cache_path`). **Delete the old bio run dirs** (or move them aside), then retrain **without** `--skip-complete`:

```bash
cd PartI/nn_model
conda activate parti_nn

# Remove mistaken MNIST-cache bio checkpoints (art runs are OK)
rm -rf runs/biological/gru/H512/p28/fashion/baseline/gru_bio_H512_p28_fashion_fixedk_pure_builtin_baseline
rm -rf runs/biological/rnnfull/H512/p28/fashion/baseline/rnn_bio_full_H512_p28_fashion_fixedk_pure_builtin_baseline

python scripts/train_grid_manifest.py \
  --manifest grids/fashion_h512/manifest.json \
  --grid-dir runs/grids/fashion_h512 \
  --only gru_bio_H512_p28_fashion_fixedk_pure_builtin_baseline,rnn_bio_full_H512_p28_fashion_fixedk_pure_builtin_baseline
```

After training, `config.json` must list `pfashion_mnist_cache_p28.pt`.
