# PC2 — ART GRU B-match (H512 p=28)

Train the two thesis comparators that match `gru_bio` **gradient-active B** (not `C_full` interim runs).

| run_id | target B | H | trainable (solved) | BIO rows linked |
|--------|----------|---|-------------------|-----------------|
| `art_gru_H512_p28_B11951` | 11951 | 41 | 11941 | baseline, tau, lambda, pool, lr_* |
| `art_gru_H512_p28_B13141` | 13141 | 43 | 13039 | `output_pc_minus_l4` readout variant |

Manifest: [`grids/final_h512_art_pc2_gru_manifest.json`](../final_h512_art_pc2_gru_manifest.json)

## Preflight

```bash
cd PartI/nn_model
export PYTHONPATH="$PWD/src"
PY=~/miniconda3/envs/parti_nn/bin/python

$PY scripts/print_h512_param_ledger_b.py --gru
test -f ../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt
```

Expect `gru_bio` baseline **B = 11951**; closed-form GRU trainable at H=41 is **11941**.

## One-command launch

```bash
cd PartI/nn_model
bash scripts/launch_final_h512_art_pc2_gru.sh
```

## Monitor

```bash
tail -f runs/grids/final_h512_art/pc2_gru/launch.log
cat runs/grids/final_h512_art/pc2_gru/grid_summary.csv
```

## Success

- `runs/artificial/gru/B/H512_p28_fixedk_pure/art_gru_H512_p28_B11951/best_model.pt`
- `runs/artificial/gru/B/H512_p28_fixedk_pure/art_gru_H512_p28_B13141/best_model.pt`
- `grid_summary.csv`: `status=ok`, small `|param_match_delta|` vs target B
- Audit notebook: [`notebooks/09_gru_bio_b_match_audit.ipynb`](../../notebooks/09_gru_bio_b_match_audit.ipynb)

## Not the same as

- `art_gru_H512_p28_C_full` — C-target approximate match (interim temporal studies only)
- p=16 `art_gru_H512_p16_B9311` — separate runbook row
