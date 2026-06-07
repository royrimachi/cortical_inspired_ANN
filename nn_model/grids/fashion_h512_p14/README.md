# Fashion-MNIST H512 p=14 baselines

Same cortical connectivity as MNIST (`H512_within_fixedk_pure`), **same** `perm_784.pt`, separate cache file.

## Build cache (required before training)

```bash
cd PartI/cortical_v2_prep
conda activate parti_nn
PYTHONPATH=src python -m cortical_v2_prep --config configs/h512_fashion_p14.yaml \
  build_mnist_cache \
  --dataset fashion_mnist \
  --pixels-per-step 14 \
  --reuse-perm artifacts/H512_within_fixedk_pure/perm_784.pt
```

`--reuse-perm` is **mandatory** for `fashion_mnist`.

Output: `artifacts/H512_within_fixedk_pure/pfashion_mnist_cache_p14.pt`

## Regenerate manifest

```bash
cd PartI/nn_model
python grids/fashion_h512_p14/build_fashion_p14_manifest.py
```

## Train (4 runs: 2 bio + 2 art B-match)

```bash
python scripts/train_grid_manifest.py \
  --manifest grids/fashion_h512_p14/manifest.json \
  --grid-dir runs/grids/fashion_h512_p14
```

Runs land under `runs/biological/.../p14/fashion/` and `runs/artificial/.../p14/fashion/{B}/`.

Historical PC2 combined launch: [`../old_grids/pc2_fashion_p14_random_conn/PC2_LAUNCH.md`](../old_grids/pc2_fashion_p14_random_conn/PC2_LAUNCH.md). Use `run_thesis_suite.py` for new work.
