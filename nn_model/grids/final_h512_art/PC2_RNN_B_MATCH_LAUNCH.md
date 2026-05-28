# PC2 — ART RNN B-match (H512 p=28)

Train the two thesis comparators that match `rnn_bio_full` **gradient-active B** (not the interim `C_full` runs).

| run_id | target B | H | BIO rows linked |
|--------|----------|---|-----------------|
| `art_rnn_H512_p28_B10927` | 10927 | 64 | baseline, tau, lambda, pool, lr_* |
| `art_rnn_H512_p28_B12117` | 12117 | 68 | `output_pc_minus_l4` readout variant |

Manifest: [`grids/final_h512_art_pc2_rnn_manifest.json`](../final_h512_art_pc2_rnn_manifest.json)

## PC2 checkout (andreu-cuina)

```bash
cd ~/cortical_inspired_ANN/nn_model
git pull   # needs: scripts/launch_final_h512_art_pc2_rnn.sh, train_grid_final_h512_art.py, grids/final_h512_art_pc2_rnn_manifest.json
```

Manifest paths use `/home/tfg/...` placeholders; the trainer remaps them to **this** repo via `_portable_path` (same as other PC2 grids).

## Preflight (parameter audit)

```bash
cd ~/cortical_inspired_ANN/nn_model
export PYTHONPATH="$PWD/src"
PY=~/miniconda3/envs/parti_nn/bin/python   # or: export PY=...

$PY scripts/print_h512_param_ledger_b.py
test -f ../cortical_v2_prep/artifacts/H512_within_fixedk_pure/pmnist_cache_p28.pt
```

Expect `rnn_bio_full` baseline **B = 10927** with readout term **2280** (not 2000).

## One-command launch

**From repo root** (not an absolute `/home/tfg/...` path):

```bash
cd ~/cortical_inspired_ANN/nn_model
bash scripts/launch_final_h512_art_pc2_rnn.sh
```

## Monitor

```bash
tail -f runs/grids/final_h512_art/pc2_rnn/launch.log
cat runs/grids/final_h512_art/pc2_rnn/grid_summary.csv
```

## Success

- `runs/artificial/rnn/B/H512_p28_fixedk_pure/art_rnn_H512_p28_B10927/best_model.pt`
- `runs/artificial/rnn/B/H512_p28_fixedk_pure/art_rnn_H512_p28_B12117/best_model.pt`
- `grid_summary.csv`: `status=ok`, `|param_match_delta| < ~150`
- `best_val_acc` roughly 0.94+ after early stopping

## Manual grid (equivalent)

```bash
nohup $PY scripts/train_grid_final_h512_art.py \
  --manifest grids/final_h512_art_pc2_rnn_manifest.json \
  --grid-dir runs/grids/final_h512_art/pc2_rnn \
  --only art_rnn_H512_p28_B10927,art_rnn_H512_p28_B12117 \
  > runs/grids/final_h512_art/pc2_rnn/launch.log 2>&1 &
```

## Not the same as

- `art_rnn_H512_p28_C_full` (H=63, C-target ~10647) — interim temporal only
- `EXP_art_p28_B_rnn` (H=238, old reference) — pre–H512-pure layout
