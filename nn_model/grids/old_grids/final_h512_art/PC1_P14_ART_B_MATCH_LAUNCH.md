# PC1 — p14 ART B-match launch (GRU + RNN)

Run p14 artificial baselines matching biological p14 baseline **B** targets.

Manifest:

- `grids/final_h512_art_pc1_p14_manifest.json`

Runs:

| run_id | model_type | target B | H | solved trainable | abs delta |
|---|---|---:|---:|---:|---:|
| `art_gru_H512_p14_B8871` | gru | 8871 | 36 | 8902 | 31 |
| `art_rnn_H512_p14_B7847` | rnn | 7847 | 56 | 7794 | 53 |

## Cache prerequisite

Required cache:

- `../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p14.pt`

If missing, launcher stops and asks you to run:

```bash
cd PartI/nn_model
bash scripts/build_pmnist_cache_p14.sh
```

## Launch

```bash
cd PartI/nn_model
bash scripts/launch_p14_art_pc1.sh
```

Outputs:

- log: `runs/grids/final_h512_art/pc1_p14/launch.log`
- summary: `runs/grids/final_h512_art/pc1_p14/grid_summary.csv`

## Monitor

```bash
tail -f runs/grids/final_h512_art/pc1_p14/launch.log
cat runs/grids/final_h512_art/pc1_p14/grid_summary.csv
```
