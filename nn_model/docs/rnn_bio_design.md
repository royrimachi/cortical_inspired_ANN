# RNN-bio (cortical Elman) design

## Role in the four-way comparison

| Model | Dynamics | Structure |
|-------|----------|-----------|
| Artificial GRU | `nn.GRU` | Dense |
| Artificial RNN | `nn.RNN` (tanh) | Dense |
| **GRU-bio** | Gated residual GRU (r/z/h) | $W_{\mathrm{bio}}$, $M$, Dale |
| **RNN-bio** | Leaky residual Elman | Same artifacts, **no r/z gates** |

## Variants (same artifacts, different recurrence mask)

| Variant | `cell_type` | `recurrence_mode` | Recurrent input |
|---------|-------------|-------------------|-----------------|
| **RNN-bio PC** | `rnn_bio` | `pc` | $W_{\mathrm{eff}}$ with **PC columns only** |
| **RNN-bio full** | `rnn_bio_full` | `full` | $W_{\mathrm{eff}}$ with **all columns** allowed by $M$ (PC + PV + SST + VIP) |

$W_{\mathrm{eff}} = M \odot (W_{\mathrm{bio}} + \lambda \cdot \mathrm{softplus}(\delta\theta) \odot \Sigma)$ in `dense_gates.py`; full mode is **not** dense $H^2$ — it is still mask-limited by $M$, including Dale-signed inhibitory pathways.

Public classes: `RNNBioPCCell`, `RNNBioFullCell` (thin wrappers over `CorticalElmanCell`).

## Dynamics

$$
\text{pre}_t = h_{t-1}\, (W_{\mathrm{eff}} \odot \mathrm{col\_mask})^{\top},\quad
\tilde h_t = \tanh(\text{pre}_t + \mathrm{drive}_t + b_{\mathrm{rec}}),\quad
h_t = h_{t-1} + \alpha \odot (\tilde h_t - h_{t-1})
$$

PC-only: `col_mask` = PC laminar bins. Full: `col_mask` = all ones on allowed $M$ columns.

- `drive` from thalamus (L4/L6 PC rows) unchanged.
- `bias_rec_init` defaults to `bias_h_init` (0.0), same as GRU-bio candidate path.
- **No reset gate** $r_t$: $\text{pre}_t$ is not attenuated when $|h|$ or $|W h|$ grows.

### Tanh saturate-and-drop (training risk)

In GRU-bio, $r_t$ can shrink the recurrent input before the candidate path. In RNN-bio, $\Delta\Theta$ plus `fan_in_scale` can push $\text{pre}_t$ into **flat tanh regions** (gradient $\approx 0$), causing early plateau or unstable loss.

**Mitigations (in order):**

1. `pre_tanh_clip=8.0` on Elman (clamp $\text{pre}+\text{drive}+b$ before $\tanh$; default in training/gatekeeper).
2. Zero `b_rec` gradients after `backward()` (BPTT can produce $\sim 10^{30}$ spikes even with clamp; readout/thalamus still learn).
3. `grad_clip_max = 10.0` on Elman **training** (default if clip was 0). **Avoid** `clip=1.0` — it zeros tiny $\Delta\Theta$ grads.
4. Gatekeeper: target **0.25** (`GATE_TARGET_ACC_GRID`) for Elman; **0.90** remains GRU-bio strict diagnostic. `lr >= 0.03` in gatekeeper Adam.
5. Do **not** copy `bias_r_init=2.0` to $b_{\mathrm{rec}}$ (reset-gate prior; saturates $\tanh$).
6. Do **not** globally reduce $\alpha$ as the first fix.

## Parameter ledger (p=16, H=512)

### GRU-bio — interpretation A (trainable)

Sum of all `requires_grad` parameters:

| Component | Count |
|-----------|------:|
| $3 \times \delta\theta$ ($3 H^2$ dense) | 786,432 |
| $b_r, b_z, b_h$ | 1,536 |
| `thalamus.W_in` (full $H \times p$) | 8,192 |
| readout | 2,000 |
| **A** | **798,160** |

### GRU-bio — interpretation B (gradient-active)

| Term | Rule | Count |
|------|------|------:|
| Plasticity | $\mathrm{nnz}(M \odot m_{\mathrm{pv}}^{(r)}) + \mathrm{nnz}(M \odot m_{\mathrm{sst}}^{(z)}) + \mathrm{nnz}(M \odot m_{\mathrm{vip}}^{(z)}) + \mathrm{nnz}(M \odot m_{\mathrm{pc}}^{(h)})$ | 113,409 |
| Biases | $3H$ | 1,536 |
| Thalamus | active rows $\times p$ | 3,520 |
| Readout | trainable readout | 2,000 |
| **B** | | **120,465** |

Per-gate masked edges: PV 11,133 + SST/VIP 12,432 + PC 89,844 = 113,409 (= $\mathrm{nnz}(M)$ once; not $\times 3$).

**Not** “÷3 because we remove gates”: removing r/z removes **stacks** from A and **masked edge sums** from B; column masks already make B ≠ $3 \times$ full $H^2$.

### RNN-bio — PC (`rnn_bio`)

| | A | B (ledger) |
|--|--:|--:|
| Count | 272,848 | **95,876** (plasticity 89,844 + biases + thalamus + readout) |

### RNN-bio — full (`rnn_bio_full`)

| | A | B (ledger) |
|--|--:|--:|
| Count | 272,848 | **119,441** (plasticity 113,409 = $\mathrm{nnz}(M)$) |

Ledger **B** uses $\mathrm{nnz}(M \odot m_{\mathrm{rec}})$ for the plasticity term; the column mask differs between PC-only and full recurrence.

**Linus objection:** RNN-bio has lower B than GRU-bio because **gate ablation removes two plasticity stacks**, not because we arbitrarily handicapped the model. For artificial RNN B-match against PC Elman, use `p16_elman_B.yaml` (target **95,876**); full Elman B-match targets **119,441**.

## Persistence (`config.json`)

Every run must include:

```json
"cell_type": "rnn_bio",
"cell": { "cell_type": "rnn_bio", "recurrence_mode": "pc", "pre_tanh_clip": 8.0, ... }
```

Full runs: `"cell_type": "rnn_bio_full"`, `"recurrence_mode": "full"`.

Default when field missing: `gru_bio`. Legacy runs may use `gru_gated` / `elman_pc` (normalized on load). `load_state_dict(strict=True)` raises a clear error if checkpoint keys do not match `cell_type`.

## Training

```bash
python scripts/train_grid_thesis.py \
  --artifacts-dir TFG/PartI/cortical_v2_prep/artifacts \
  --runs-root runs/v2_grid_thesis_p16 \
  --pixels-per-step 16 --epochs 150 --only P16_Elman --device cuda
```

Gatekeeper (if p=16 stalls at ~25%, try **p=28**, `T=28` — shorter BPTT for ungated Elman):

```bash
PYTHONPATH=src python scripts/gatekeeper_elman_sweep.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --device cuda \
  --target-acc 0.90 \
  --pixels-per-step 16 \
  --grid p16 \
  --tag p16_90_v1 \
  --out-dir runs/elman_gatekeeper_sweep
```

Results land in `runs/elman_gatekeeper_sweep/<tag>/sweep_results.csv` (each `--tag` is a separate subdirectory).

Three-way gatekeeper (GRU-bio + RNN-bio PC + full):

```bash
PYTHONPATH=src python scripts/gatekeeper_bio_compare.py \
  --artifacts-dir ../cortical_v2_prep/artifacts \
  --device cuda --target-acc 0.90 \
  --pixels-per-step 16,28 \
  --cell-types gru_bio,rnn_bio,rnn_bio_full \
  --tag compare_p16_p28_90_v1
```

Single run: `run_gatekeeper(..., cell_type='rnn_bio', pixels_per_step=28, target_acc=0.90)`.
Default target without `target_acc` is **0.25** for Elman (GRU-bio strict diagnostic remains 0.90).
