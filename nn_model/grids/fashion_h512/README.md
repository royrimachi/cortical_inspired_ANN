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
python scripts/train_grid_manifest.py \
  --manifest grids/fashion_h512/manifest.json \
  --grid-dir runs/grids/fashion_h512
```

Runs land under `runs/biological/.../p28/fashion/baseline/` and `runs/artificial/.../p28/fashion/{B}/`.
