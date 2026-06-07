# Train-time input augmentation (H512 p=28)

Train-only corruption on MNIST p-MNIST sequences; val/test stay clean.

| Condition | Parameter |
|-----------|-----------|
| Gaussian noise | σ = 0.2 (per value, every timestep; clipped to [0,1]) |
| Packet silence | 20% of timesteps zeroed per sequence |

8 runs: 4 baseline-equivalent models × 2 augment conditions (separate ablations).

## Regenerate manifest

```bash
cd PartI/nn_model
python grids/input_augment_h512_p28/build_input_augment_manifest.py
```

## Train

```bash
conda activate parti_nn
export PYTHONPATH="$PWD/src"

python scripts/train_grid_manifest.py \
  --manifest grids/input_augment_h512_p28/manifest.json \
  --grid-dir runs/grids/input_augment_h512_p28
```

Preflight: `../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt`

## Output layout

- Bio noise: `runs/biological/{gru,rnnfull}/H512/p28/trainaug_noise/<run_id>/`
- Bio drop: `runs/biological/{gru,rnnfull}/H512/p28/trainaug_drop/<run_id>/`
- Art: `runs/artificial/{gru,rnn}/H512/p28/{B}/<run_id>/`

Post-train `config.json` includes `"train_augment": {"noise_sigma": ..., "packet_drop_frac": ...}`.

Eval-time stress sweeps (unchanged) use [`scripts/run_bio_vs_art_stress.py`](../scripts/run_bio_vs_art_stress.py).

## Analysis (after training)

```bash
python scripts/audit_trainaug_runs.py
python scripts/export_trainaug_linus_tables.py
```

- Notebook: [`notebooks/12_trainaug_bio_vs_art_comparison.ipynb`](../notebooks/12_trainaug_bio_vs_art_comparison.ipynb)
- LaTeX tables: [`docs/trainaug_h512_linus_results.tex`](../docs/trainaug_h512_linus_results.tex)
