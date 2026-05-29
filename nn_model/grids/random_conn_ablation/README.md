# Random connectivity ablation (H512 p28)

Tests whether biological performance depends on brain wiring vs matched sparsity alone.

## Build artifacts

```bash
cd PartI/cortical_v2_prep
conda activate parti_nn
PYTHONPATH=src python -m cortical_v2_prep build_random_matched \
  --reference artifacts/H512_within_fixedk_pure \
  --output artifacts/H512_within_fixedk_random_matched
```

`w_bio_blocks.pt`: global shuffle of reference nonzero values onto random masks (same per-block nnz).  
`verify_b_match.json`: exact `gradient_active` B match (delta 0).

## Train (2 bio baselines, heterogeneous builtin tau)

**Delete old confounded runs** (trained with `tau_uniform_ms: 20`) before retraining:

```bash
rm -rf runs/biological/gru/H512/p28/gru_bio_H512_p28_random_conn_builtin_baseline
rm -rf runs/biological/gru/H512/p28/random_conn_baseline/gru_bio_H512_p28_random_conn_builtin_baseline
rm -rf runs/biological/rnnfull/H512/p28/rnn_bio_full_H512_p28_random_conn_builtin_baseline
```

```bash
cd PartI/nn_model
python scripts/train_grid_manifest.py \
  --manifest grids/random_conn_ablation/manifest.json \
  --grid-dir runs/grids/random_conn_ablation
```

Output dirs: `runs/biological/{gru,rnnfull}/H512/p28/random_conn_baseline/<run_id>/`.

## Compare

```bash
python scripts/compare_random_conn_ablation.py
```

Brain baselines and art B-match controls are existing canonical runs (no retrain).
