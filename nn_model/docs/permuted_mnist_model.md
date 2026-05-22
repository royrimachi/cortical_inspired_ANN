# p-MNIST model and Marr-level description

Biological population-graph RNN for **permuted sequential MNIST** via `PMNISTBioTaskModel` (core `rnn.py` unchanged).

## Computational level (Marr)

- **Task:** 10-way digit classification from a causal permuted pixel stream.
- **Memory:** Recurrent connectivity on the blueprint mask (`W`), not membrane leak (`α = 0` by default).
- **Comparison:** Gate G0 (flat logistic) sees all pixels at once; the bio RNN must approach that accuracy under causal constraints.

## PMNISTBioTaskModel (optimized defaults)

| Feature | Default | Rationale |
|---------|---------|-----------|
| Readout | `last` on `L5_PC` | Decision after full sequence \(h_T\) |
| Initial state | `h0 = 0` (`--h0-std 0`) | Trial onset from baseline |
| Thalamic init | Kaiming `B_in`, `B_in_l5` | Non-zero sensory drive at step 0 |
| Sensory gain | Learnable `gamma_in` (init 0.1) | Thalamic gain control vs fixed attenuation |
| Plasticity | Thalamus+head → full `Θ` | Marr scaffold + staged adaptation |
| Leak | Off | Long-range memory from recurrence |

```text
u_eff = gamma_in * u_raw
pre = γ · (W h + b + B_in u_eff)
h_{t+1} = tanh(pre)                    # α = 0 (no leak)
logits = head(h_T[L5_PC])
```

## Plasticity schedule

| Stage | CLI | Trainable | Frozen |
|-------|-----|-----------|--------|
| S1 (optional) | `--stage1-epochs 3` | `B_in`, bias, head, `gamma_in` | block `Θ` (or `delta`) |
| S2 (main) | `--stage2-epochs 20` | all above + block plasticity | mask, Dale |

`--plasticity-mode full_from_start` trains recurrence from epoch 1. Default `--stage1-epochs 0` skips S1.

Optimizer: Adam with param groups — head/thalamus at `lr`, blocks at `lr * 0.3` (`--lr-blocks-scale`).

## Dynamics preset

`--dynamics-preset pmnist_learning` sets `global_gain=0.8`, `inh_gain=2.0`, `gamma_in` init `0.1`. Override per knob with `--global-gain`, etc.

## Weight modes

- **`conductance`** (default): trainable `softplus(Θ)` per active block.
- **`masked_residual`**: frozen `theta_bio`, trainable `delta` with `softplus(theta_bio + delta)` — Linus-style scaffold + task residual (`--weight-mode masked_residual`).

## Checkpoints

`best_val_acc.pt` includes `gamma_in`, `plasticity` stage tag, `perm`, and full `config`.

## References

- Le et al. (2015) — p-MNIST benchmark.
- Challenge README: [`../src/nn_model/challenges/permuted_mnist/README.md`](../src/nn_model/challenges/permuted_mnist/README.md)
