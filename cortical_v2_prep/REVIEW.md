# Cortical V2 prep — human review

Pre-model phase only: frozen topology + MNIST cache. No GRU / training here.

## Linus / V2 mapping

| Concept | Prep artifact |
|---------|---------------|
| Fixed scaffold `W_bio` | `artifacts/w_bio_blocks.pt` |
| Mask `M` | `artifacts/topology.pt` → `M` |
| Dale `Σ` (per source bin) | `topology.pt` → `dale_sign` |
| Trainable `ΔW` / `softplus(ΔΘ)⊙Σ` | **Not in prep** (nn_model/v2/) |
| PV/SST/VIP gate wiring | **Model phase** |
| Thalamic routing L4/L6 PC | **Model phase** (`W_in` mask) |
| Readout L23+L5 PC | **Model phase** |

## Locked conventions

- **Column state** `h_t ∈ R^{H×1}`; block multiply `z_tgt += W_st @ h_src`.
- **Block shape** on disk: `(n_tgt, n_src)` keyed `s_SS_t_TT`.
- **`W_bio` pre-signed** at extract; `w_bio_presigned=true`, do not re-apply Dale in V2 forward.
- **`n_b` policy:** floor + proportional largest-remainder (not V1 `lambda_scale` + cap).

## Hyperparameters (manifest)

- `H_ceiling` = 256
- `N_native` = 209017 (pathway-level `max_t n_src[b,t]` per bin)
- Compression ≈ 816.5×
- `tau_mask` = 0.01
- Active blocks = 92
- `csv_mu_sign_convention` = magnitude
- Blueprint SHA256: `2cc185ab715de828…`

## Native vs capped bin widths

| Bin | N_raw | n_b | % of H |
|-----|------:|----:|-------:|
| L23_PC | 53475 | 53 | 20.70% |
| L23_PV | 4356 | 8 | 3.12% |
| L23_SST | 1636 | 6 | 2.34% |
| L23_VIP | 1368 | 5 | 1.95% |
| L4_PC | 32134 | 34 | 13.28% |
| L4_PV | 1176 | 5 | 1.95% |
| L4_SST | 599 | 5 | 1.95% |
| L4_VIP | 354 | 4 | 1.56% |
| L5_PC | 35365 | 36 | 14.06% |
| L5_PV | 3488 | 7 | 2.73% |
| L5_SST | 1033 | 5 | 1.95% |
| L5_VIP | 972 | 5 | 1.95% |
| L6_PC | 66765 | 65 | 25.39% |
| L6_PV | 3595 | 7 | 2.73% |
| L6_SST | 1743 | 6 | 2.34% |
| L6_VIP | 958 | 5 | 1.95% |
| **TOTAL** | **209017** | **256** | 100% |

## Artifact paths

- `/home/tfg/TFG/PartI/cortical_v2_prep/artifacts/H256_within_fixedk_pure/topology.pt`
- `/home/tfg/TFG/PartI/cortical_v2_prep/artifacts/H256_within_fixedk_pure/w_bio_blocks.pt`
- `/home/tfg/TFG/PartI/cortical_v2_prep/artifacts/H256_within_fixedk_pure/manifest.json`
- `/home/tfg/TFG/PartI/cortical_v2_prep/artifacts/H256_within_fixedk_pure/summary.txt`
- `/home/tfg/TFG/PartI/cortical_v2_prep/artifacts/H256_within_fixedk_pure/bin_widths.png`
- `/home/tfg/TFG/PartI/cortical_v2_prep/artifacts/H256_within_fixedk_pure/pmnist_cache_p4.pt` (gitignored)

## V1 vs V2 width policy (do not mix experiments)

V1 `biological_n_per_bin` uses `lambda_scale * n_src` then iterative cap.
This prep uses **H_ceiling=512** with floor=4 and proportional allocation.
Old capped dev runs (~800 units) are a different scale.

## Verification log

# verify run
topology OK: H=256 blocks=92 sign_violations=0
within masks OK: blocks=92 nnz=487
reload determinism OK; csv_sha256 match
MNIST cache OK [pmnist_cache_p28.pt]: train (55000, 28, 28) val (5000, 28, 28) T=28 D=28
G0 sklearn: train_n=5000 val_n=1000 acc=0.8940 (threshold>0.85)
G0_INTERPRETATION: non-temporal ceiling on flattened permuted pixels; permutation-invariant linear readout.
