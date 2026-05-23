# Bio vs artificial benchmark platform

Reproducible comparison: cortical (bio-inspired) vs parameter-matched **GRU** and **Elman RNN** on the same p-MNIST protocol.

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

- **Plasticity:** `3 × nnz(M_dense)` per gate (nnz verified equal across r/z/h).
- **Biases:** `3×H`; **thalamus:** active rows × `input_dim` (= `p`); **readout:** L23/L5 head.

### Artificial GRU/RNN

- **A ≈ B** (fully dense). Parameter budget is dominated by **`input_proj` (D×H)** and **`core` (≈3H² for GRU)**.

### Input dimension and hidden size at different `p`

At fixed match count (~347k for B at p=16), increasing `p` increases `D` (pixels per step). The input projection `D×H` absorbs more of the budget, so binary search returns **slightly smaller `H`** at p=28 than at p=16 (e.g. GRU B-match: H≈238 @ p=16 vs H≈237 @ p=28). The cortical column uses **thalamic row masking** instead of a full dense `D×H` input matrix, so this trade-off is architectural—not a bug in the ledger.

## Reference runs

[`runs/benchmark/refs.json`](../runs/benchmark/refs.json):

- `p16_cortical_50ep` — epoch-fair cortical @ p=16 (~83% val, 50 epochs)
- `p16_cortical` — extended P16_C (150 epochs, ~90.7% val)
- `p28_cortical` — p=28 cortical (100 epochs in ref config)

Artificial **`epochs_override`** in YAML (often **10** — val usually peaks by epoch 1–2 for GRU). Checkpoints still store **best val epoch**.

## Suite configs

| Protocol | p | Match | Cortical ref | Art. epochs |
|----------|---|-------|--------------|-------------|
| `p16_50ep.yaml` | 16 | A | `p16_cortical_50ep` | 50 |
| `p16_50ep_B.yaml` | 16 | B | `p16_cortical_50ep` | 10 |
| `p28_matchA.yaml` | 28 | A | `p28_cortical` | 10 |
| `p28_matchB.yaml` | 28 | B | `p28_cortical` | 10 |

```bash
cd TFG/PartI/nn_model
python scripts/run_bio_art_benchmark.py \
  --protocol benchmark/configs/p16_50ep_B.yaml \
  --phase train,eval,report --device cuda
```

## Outputs

```
runs/benchmark/<suite_id>_YYYYMMDD/
  manifest.json          # param_match_target, match_target_count, A/B ledgers
  cortical/              # symlink to reference run
  gru/  rnn/
  eval_clean.json
  eval_stress.json
  comparison_report.md
```

## Isolation

- `nn_model_artificial` never imports `nn_model_biological`.
- `nn_model.benchmark` imports both only at orchestration boundaries.
