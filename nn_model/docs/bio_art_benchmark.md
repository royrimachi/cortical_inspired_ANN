# Bio vs artificial benchmark platform

Reproducible comparison: cortical (bio-inspired) vs parameter-matched **GRU** and **Elman RNN** on the same p-MNIST protocol.

## Four-way thesis comparison (biological + artificial)

| Model | `cell_type` | Recurrence | Gates |
|-------|-------------|------------|-------|
| **GRU-bio** | `gru_bio` | r / z / h stacks on $W_{\mathrm{eff}}$ | Yes |
| **RNN-bio PC** | `rnn_bio` | Elman on $W_{\mathrm{eff}}$ (PC columns only) | No |
| **RNN-bio full** | `rnn_bio_full` | Elman on full $W_{\mathrm{eff}}$ ($M$-allowed columns) | No |
| **Artificial GRU / RNN** | — | Dense `nn.GRU` / `nn.RNN` | GRU only |

Thesis grid run IDs (150 epochs, same `cortical_v2_prep` artifacts):

| p | GRU-bio | RNN-bio PC | RNN-bio full |
|---|---------|------------|--------------|
| 16 | `P16_C` | `P16_Elman` | `P16_ElmanFull` |
| 28 | `P28_C` | `P28_Elman` | `P28_ElmanFull` |

Elman rows use `lr=5e-3` (aligned with gatekeeper winners at 0.90). Gate all three biological variants before long training:

```bash
PYTHONPATH=src python scripts/gatekeeper_bio_compare.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --device cuda --target-acc 0.90 \
  --pixels-per-step 16,28 \
  --cell-types gru_bio,rnn_bio,rnn_bio_full \
  --tag compare_p16_p28_90_v1
```

One-off Elman full training:

```bash
PYTHONPATH=src python -m nn_model_biological.train \
  --run-id P16_ElmanFull --cell-type rnn_bio_full \
  --pixels-per-step 16 --lr 5e-3 --grad-clip-max 10.0 \
  --epochs 150 --artifacts-dir ../cortical_v2_prep/artifacts
```

Ledger A/B for all three cortical types: [`bio_art_param_ledger.ipynb`](../notebooks/bio_art_param_ledger.ipynb) or `ParamLedger` via `ledger_cortical()` — breakdown key `plasticity_gradient_active` reports per-gate (GRU) or column-masked (Elman) plasticity.

## Data splits (train / val / test)

| Split | Size | Role |
|-------|------|------|
| Train | 55,000 | MNIST train minus val holdout |
| Val | 5,000 | Held out from MNIST train (`val_size=5000`) |
| Test | 10,000 | MNIST official test set |

Training optimizes on **train** and selects `best_model.pt` by **val** each epoch. Benchmark **eval** reports **test** accuracy on the held-out 10k (not used during training).

## Notebook workflow (recommended order)

| Step | Notebook | Purpose |
|------|----------|---------|
| 1 | [`bio_art_param_ledger.ipynb`](../notebooks/bio_art_param_ledger.ipynb) | **Before training** — A/B ledger, solve `H` for both match modes |
| 2 | CLI `run_bio_art_benchmark.py` | Train baselines, eval, report |
| 3 | [`bio_vs_artificial_comparison.ipynb`](../notebooks/bio_vs_artificial_comparison.ipynb) | Results dashboard |
| 4 | [`bio_art_benchmark_analysis.ipynb`](../notebooks/bio_art_benchmark_analysis.ipynb) | Stress tests |

## Parameter ledger (A / B; C later)

| ID | Field | Definition |
|----|-------|------------|
| **A** | `trainable` | `sum(p.numel() for p in model.parameters() if p.requires_grad)` |
| **B** | `gradient_active` | Plasticity at mask-nonzero edges + biases + active thalamus/readout |
| **C** | `total_storage` | *(deferred)* Includes frozen `W_bio`, `M`, `Σ` |

### Match modes (YAML: `param_match_target`)

| Target | YAML value | Cortical meaning | Artificial `H` search |
|--------|------------|------------------|------------------------|
| **A-match** | `trainable_A` (default) | Dense `delta_theta` tensors count in A | `solve_hidden_size(A)` |
| **B-match** | `gradient_active_B` | Effective plasticity budget | `solve_hidden_size(B)` |

`ParamLedger` exposes **integer fields** `trainable` and `gradient_active` (not methods). The harness uses [`match_target_count()`](src/nn_model/benchmark/param_ledger.py) before training.

### Cortical (B breakdown)

- **Plasticity (GRU):** sum of per-gate `nnz(M ⊙ col_mask_gate)` (PV/SST/VIP/PC partition; equals `nnz(M)` once, not `×3`).
- **Plasticity (Elman):** `nnz(M ⊙ col_mask_rec)` (PC-only vs full mask).
- **Biases:** `3×H`; **thalamus:** active rows × `input_dim` (= `p`); **readout:** L23/L5 head.

### Artificial GRU/RNN

- **A ≈ B** (fully dense). Parameter budget is dominated by **`input_proj` (D×H)** and **`core` (≈3H² for GRU)**.

### Input dimension and hidden size at different `p`

At fixed match count (~120k for GRU B at p=16), increasing `p` increases `D` (pixels per step). The input projection `D×H` absorbs more of the budget, so binary search returns **slightly smaller `H`** at p=28 than at p=16 (e.g. GRU B-match: H≈139 @ p=16 after the corrected ledger). Suite artifacts trained against the old B≈347k target are **not comparable** to the corrected ledger without re-running `p16_50ep_B` / `p28_matchB`. The cortical column uses **thalamic row masking** instead of a full dense `D×H` input matrix, so this trade-off is architectural—not a bug in the ledger.

## Artificial-only training (PC2 — recommended)

No `refs.json`, no biological training runs. Targets A/B come from **artifacts topology** via `cortical_ledger_from_artifacts()`.

```bash
cd TFG/PartI/nn_model
export PYTHONPATH=src

python scripts/preflight_artificial_grid.py --run-date 20260525

python scripts/train_artificial_grid.py \
  --pixels-per-step 16,28 --match A,B --model-type gru,rnn \
  --epochs-a 50 --epochs-b 10 --dry-run --run-date 20260525

EPOCHS_A=50 EPOCHS_B=10 bash scripts/run_bio_art_pc2.sh --preflight-only

EPOCHS_A=50 EPOCHS_B=10 RUN_DATE=20260525 DEVICE=cuda \
  bash scripts/run_bio_art_pc2.sh
# Detached: prints PID; log -> runs/artificial/grid_<date>.log
# tail -f runs/artificial/grid_20260525.log
```

`run_bio_art_pc2.sh` runs preflight in the foreground, then starts training with `nohup` (unless `FOREGROUND=1`). Writes `runs/artificial/grid_manifest_<date>.json` when all 8 jobs finish. GPU memory is released between sequential jobs.

See [`runs/artificial/README.md`](../runs/artificial/README.md).

## Full comparison suite (optional, later)

Requires [`runs/benchmark/refs.json`](../runs/benchmark/refs.json) (gitignored — create locally) pointing at **completed cortical runs**:

## Single-suite CLI (legacy layout optional)

```bash
cd TFG/PartI/nn_model
python scripts/run_bio_art_benchmark.py \
  --protocol benchmark/configs/p16_50ep_B.yaml \
  --suite-dir runs/artificial/suites/p16_B_20260525 \
  --phase train,eval,report --device cuda
```

## Outputs (`output_layout: artificial_v2`)

```
runs/artificial/
  suites/p16_A_<date>/
    manifest.json          # match_label, checkpoint_roots, A/B ledgers
    cortical/              # symlink to reference run
    eval_clean.json, eval_stress.json
    comparison_report.md, comparison_report.csv
    run.log
  gru/A/p16_<date>/EXP_bench_.../
    best_model.pt, best_meta.json, metrics.csv, config.json
  gru/B/p16_<date>/...
  rnn/A/...
  rnn/B/...
```

Legacy flat layout (`runs/benchmark/<suite_id>_<date>/gru/...`) remains the default when `output_layout` is omitted.

Stale pre-fix runs: [`runs/benchmark/README_STALE.md`](../runs/benchmark/README_STALE.md).

## Isolation

- `nn_model_artificial` never imports `nn_model_biological`.
- `nn_model.benchmark` imports both only at orchestration boundaries.
