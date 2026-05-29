# PC2 — Fashion p14 + random conn (matched τ)

Six runs for PC2: Fashion-MNIST **p=14** (4 models) + random connectivity **p=28** re-run (2 bio, heterogeneous builtin τ).

| Block | Runs | p |
|-------|------|---|
| Fashion-MNIST | gru bio, rnn bio, art gru B8871, art rnn B7847 | 14 |
| Random conn | gru bio, rnn bio | 28 |

## Preflight

```bash
cd PartI/nn_model
conda activate parti_nn
export PYTHONPATH="$PWD/src"

# Fashion p14 cache (same perm as MNIST p14)
test -f ../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pfashion_mnist_cache_p14.pt
test -f ../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p14.pt
test -f ../cortical_v2_prep/artifacts/H512_within_fixedk_random_matched/pmnist_cache_p28.pt
test -d ../cortical_v2_prep/artifacts/H512_within_fixedk_random_matched/w_bio_blocks.pt 2>/dev/null || \
  test -f ../cortical_v2_prep/artifacts/H512_within_fixedk_random_matched/w_bio_blocks.pt

python grids/fashion_h512_p14/build_fashion_p14_manifest.py
python grids/pc2_fashion_p14_random_conn/build_pc2_manifest.py
```

Build Fashion p14 cache if missing:

```bash
cd PartI/cortical_v2_prep
PYTHONPATH=src python -m cortical_v2_prep --config configs/h512_fashion_p14.yaml \
  build_mnist_cache --dataset fashion_mnist --pixels-per-step 14 \
  --reuse-perm artifacts/H512_within_fixedk_pure/perm_784.pt
```

## Launch

Remove confounded random-conn checkpoints (τ=20 ms v1 runs):

```bash
cd PartI/nn_model
rm -rf runs/biological/gru/H512/p28/gru_bio_H512_p28_random_conn_builtin_baseline
rm -rf runs/biological/gru/H512/p28/random_conn_baseline/gru_bio_H512_p28_random_conn_builtin_baseline
rm -rf runs/biological/rnnfull/H512/p28/rnn_bio_full_H512_p28_random_conn_builtin_baseline
```

Train all 6 runs (do **not** use `--skip-complete` on first pass):

```bash
python scripts/train_grid_manifest.py \
  --manifest grids/pc2_fashion_p14_random_conn/manifest.json \
  --grid-dir runs/grids/pc2_fashion_p14_random_conn
```

## Monitor

```bash
tail -f runs/grids/pc2_fashion_p14_random_conn/grid_errors.log
cat runs/grids/pc2_fashion_p14_random_conn/grid_summary.csv
```

## Success

- `grid_summary.csv`: 6 rows, `status=ok`
- Fashion bio `config.json`: `cache_path` contains `pfashion_mnist_cache_p14.pt`
- Random conn `config.json`: no `tau_uniform_ms`; `tau_ms` shows PC 20 / PV 10 / SST 15 / VIP 15
- `python scripts/compare_random_conn_ablation.py` reports non-zero val acc

## Related

- [`../fashion_h512_p14/README.md`](../fashion_h512_p14/README.md)
- [`../random_conn_ablation/README.md`](../random_conn_ablation/README.md)
