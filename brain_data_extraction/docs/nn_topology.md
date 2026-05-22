# Population-Graph RNN: tensor topology and biological wiring

This note fixes the **computational topology** for Part III: a recurrent network whose **sparsity structure and signs** are prescribed by the production biological blueprint, without implementing the training loop or PyTorch modules yet.

**Convention (matches extraction and plots):** matrix rows index the **presynaptic** population bin \(s\); columns index the **postsynaptic** bin \(t\). Block \(W^{(s\to t)}\) sends activity from segment \(s\) to segment \(t\).

---

## Data sources (production run)

| Role | Path (from Part I repo root) |
|------|-------------------------|
| Master pathway table (\(P_{\text{density}}\), \(\mu_{\text{weight}}\), \(\sigma_{\text{weight}}\), \(\mu_{\text{dist}}\), …) | [`brain_data_extraction/data/generated/prod-run/biological_blueprint.csv`](../data/generated/prod-run/biological_blueprint.csv) |
| Spatial pathway stats only | [`brain_data_extraction/data/generated/prod-run/matrix_D_spatial.csv`](../data/generated/prod-run/matrix_D_spatial.csv) |
| Bin index ↔ label (`bin_index`, `bin_label`, layer × cell class) | [`brain_data_extraction/scripts/mock_extraction/_common.py`](../scripts/mock_extraction/_common.py) |

**Cited values** below are from `biological_blueprint.csv` (prod-run), rows identified by `(src_bin, tgt_bin)`.

---

## 1. Bin indexing and state layout

There are \(B=16\) bins indexed \(b \in \{0,\ldots,15\}\), row-major over **(layer group, cell class)** with layer order `L23, L4, L5, L6` and cell order `PC, PV, SST, VIP` (see `bin_index` / `bin_label` in `_common.py`). Examples:

| Bin | Label |
|-----|--------|
| 0 | L23_PC |
| 4 | L4_PC |
| 8 | L5_PC |

Hidden state at time \(t\):

\[
h_t \in \mathbb{R}^{N_{\text{total}}}, \qquad
h_t = \big[h_t^{(0)\top}, h_t^{(1)\top}, \ldots, h_t^{(15)\top}\big]^\top,
\]

where \(h_t^{(b)} \in \mathbb{R}^{n_b}\) is the activity vector for bin \(b\), and

\[
\sum_{b=0}^{15} n_b = N_{\text{total}}.
\]

---

## 2. Block-sparse global weight matrix (16×16 grid)

Let \(W \in \mathbb{R}^{N_{\text{total}} \times N_{\text{total}}}\). Partition rows and columns by bin boundaries (prefix sums of \(n_b\)):

\[
W =
\begin{bmatrix}
W^{(0\to 0)} & \cdots & W^{(0\to 15)} \\
\vdots & \ddots & \vdots \\
W^{(15\to 0)} & \cdots & W^{(15\to 15)}
\end{bmatrix},
\qquad
W^{(s\to t)} \in \mathbb{R}^{n_s \times n_t}.
\]

**Biological block-sparsity.** For each ordered pair \((s,t)\), let \(P_{\text{density}}(s,t)\) be the pathway density from the blueprint. Fix a threshold \(\tau \ge 0\) (or use top-\(k\) per source row). Define the **binary population mask**

\[
M_{st} = \mathbb{1}\big[P_{\text{density}}(s,t) > \tau\big] \in \{0,1\}.
\]

**Implementation meaning:**

- If \(M_{st}=0\), the entire block \(W^{(s\to t)}\) is **absent** (hard zeros; not trained, not stored in a packed layout).
- If \(M_{st}=1\), the block is **trainable** (subject to Dale sign constraints below), typically dense **inside** the block unless you add a finer sub-mask.

The **forward linear map** from presynaptic segments to postsynaptic segment \(t\) is

\[
z_t^{(t)} = \sum_{s=0}^{15} M_{st}\, W^{(s\to t)} h_t^{(s)} \in \mathbb{R}^{n_t},
\]

which is the block form of \(z_t = W h_t\) with only allowed \((s,t)\) blocks contributing.

---

## 3. Dale-type sign constraint (presynaptic E/I)

**Rule (Dale on presynaptic identity):** **PC → sign \(+1\)** on outgoing blocks; **PV, SST, VIP → sign \(-1\)**. All magnitudes in \(\Theta^{(s\to t)}\) are then scaled by this fixed \(\sigma_s\); there is no free sign flip inside inhibitory subclasses at this abstraction.

Let the **presynaptic** bin be \(s\). From `src_label` (or equivalently the cell-class component of bin \(s\)):

\[
\sigma_s =
\begin{cases}
+1 & \text{if source cell class is PC (excitatory principal)} \\
-1 & \text{if source cell class is PV, SST, or VIP (inhibitory)}
\end{cases}
\]

This matches the functional split used in extraction (`classify_mtype` / `synapse_class` in `_common.py`).

**Constrained weights.** Store unconstrained magnitudes \(\Theta^{(s\to t)} \in \mathbb{R}^{n_s \times n_t}\) (e.g. free real parameters or nonnegative parameters \(\lvert\Theta\rvert\) followed by a sign). A minimal Dale prescription is

\[
W^{(s\to t)} = \sigma_s\, \Theta^{(s\to t)} \quad \text{whenever } M_{st}=1.
\]

(Alternative: nonnegative activations with separate E/I channels; the thesis should pick **one** convention and document it in code comments when implementing.)

---

## 4. Scaling \(N_{\text{total}}\) (thesis default)

Let \(N_{\text{src},b}\) be `n_src` for bin \(b\) from the blueprint. A simple **capacity-matched** rule:

\[
n_b = \operatorname{clip}\left(
\left\lfloor \lambda \,\frac{N_{\text{src},b}}{N_{\text{ref}}} \right\rfloor,\;
n_{\min},\;
n_{\max}
\right),
\]

with \(\lambda\) chosen so \(\sum_b n_b\) hits a GPU budget, and \(N_{\text{ref}}\) a reference count (e.g. \(N_{\text{src}}\) at L4_PC). **Design note:** the L4_PC feedforward row in [`brain_data_extraction/plots/l4_pc_drive_p_density.png`](../plots/l4_pc_drive_p_density.png) argues against shrinking **L4_PC** capacity far below other bins without justification.

---

## 5. Distance-aware initialization (Matrix D)

Pathway means \(\mu_{\text{dist}}(s,t)\) and \(\sigma_{\text{dist}}(s,t)\) are in `biological_blueprint.csv` (same pathway keys as `matrix_D_spatial.csv`). **Initialization only** (example):

\[
\operatorname{std}\big(\Theta^{(s\to t)}_{ij}\big) \propto
P_{\text{density}}(s,t)^{\alpha}
\exp\left(-\frac{\mu_{\text{dist}}(s,t)^2}{2\sigma_0^2}\right),
\]

with hyperparameters \(\alpha \ge 0\), \(\sigma_0 > 0\). Forward pass does **not** need distance unless you later add axonal delay or graph convolutions.

---

## 6. Dynamics, input, and readout

**Naming:** blueprint **mask** threshold is often written \(\tau\) in code (`P_density > tau`). **Membrane** time constants for leak dynamics are **`tau_m_*` (ms)** in `nn_model` — do not mix the two symbols. Prefer loading class \(\tau_m\) from `membrane_tau_ms.json` (see `brain_data_extraction/scripts/extract_membrane_tau.py` and `nn_model` `--tau-config` / `PARTI_TAU_M_JSON`) instead of duplicating literals in shell scripts.

**Recurrent core (Phase 1–2, no leak):**

\[
h_{t+1} = \sigma\big(\gamma \,(W h_t + B u_t + b)\big),
\]

with \(\sigma\) a pointwise nonlinearity (e.g. \(\tanh\)), \(\gamma\) the scalar `global_gain`, \(u_t\) a low-dimensional external drive, and \(B\) injecting into selected bins.

**Phase 3 (optional leaky integrator):** the implemented discrete-time update is

\[
h_{t+1} = (1-\alpha)\odot h_t + \alpha\odot \sigma\big(\gamma\,(W h_t + B u_t + b)\big),
\]

with per-unit \(\alpha\in(0,1]\) constant within each population bin (built from \(\alpha_b \le \Delta t/\tau_{m,b}\) when leak is enabled). When \(\alpha=\mathbf{1}\), this reduces to the equation above.

**Inhibitory pathway gain:** for presynaptic bins with Dale \(\sigma_s=-1\), recurrent blocks \(W^{(s\to t)}\) are multiplied by **`inh_gain`** \(\ge 1\) after the sign (optional; default 1).

| Role | Bin | `src_bin` / segment index |
|------|-----|---------------------------|
| **Primary feedforward input** | L4_PC | 4 |
| **Biological readout** (default prediction head) | **L5_PC** | **8** |

The readout is a **design choice**: a linear map \(y_t = C h_t^{(8)}\) (or \(C [h_t^{(8)}; \cdots]\) if you extend to multi-bin readouts). **L5_PC is labeled explicitly as the biological readout** in the diagram below.

### Primary feedforward “highways” (prod-run numbers)

From [`brain_data_extraction/data/generated/prod-run/biological_blueprint.csv`](../data/generated/prod-run/biological_blueprint.csv):

| Pathway | \(P_{\text{density}}\) | \(\mu_{\text{weight}}\) |
|---------|------------------------|-------------------------|
| **L4_PC → L23_PC** \((4 \to 0)\) | **0.00480962** | **0.650973** |
| **L4_PC → L5_PC** \((4 \to 8)\) | **0.0238825** | **0.683504** |

The **L4_PC → L5_PC** block carries the larger \(P_{\text{density}}\) in this pair; both are drawn as emphasized feedforward highways in the population graph.

---

## Diagram A — sixteen populations (layer subgraphs)

Mermaid **flowchart**. Only **two** feedforward highways are drawn explicitly (plus readout annotation on L5_PC); other recurrent coupling is implicit in \(W\).

```mermaid
flowchart TB
  subgraph L23bins [L23]
    L23_PC[L23_PC]
    L23_PV[L23_PV]
    L23_SST[L23_SST]
    L23_VIP[L23_VIP]
  end
  subgraph L4bins [L4]
    L4_PC[L4_PC feedforward input]
    L4_PV[L4_PV]
    L4_SST[L4_SST]
    L4_VIP[L4_VIP]
  end
  subgraph L5bins [L5]
    L5_PC["L5_PC Biological Readout"]
    L5_PV[L5_PV]
    L5_SST[L5_SST]
    L5_VIP[L5_VIP]
  end
  subgraph L6bins [L6]
    L6_PC[L6_PC]
    L6_PV[L6_PV]
    L6_SST[L6_SST]
    L6_VIP[L6_VIP]
  end
  L4_PC -->|"highway P_d=0.00481 mu_w=0.651"| L23_PC
  L4_PC -->|"highway P_d=0.0239 mu_w=0.684"| L5_PC
```

**Caption:** Presynaptic bins are **sources** (rows of \(W\)); postsynaptic bins are **targets** (columns). Numeric labels are **\(P_{\text{density}}\), \(\mu_{\text{weight}}\)** from prod-run `biological_blueprint.csv` for the two highlighted pathways.

---

## Diagram B — block tensor view

```mermaid
flowchart LR
  ht["h_t in R^N_total 16 blocks"]
  Wblk["Block-sparse W: 16x16 blocks W^(s to t)"]
  hnext["h_t+1 leaky sigma gamma W h_t + B u_t"]
  ht --> Wblk --> hnext
```

**Caption:** Only blocks with \(M_{st}=1\) are materialized; each living block has shape \(n_s \times n_t\) and obeys the Dale sign \(\sigma_s\) on presynaptic bin \(s\). With leak enabled, the map from \(h_t\) to \(h_{t+1}\) is the convex blend in §6 rather than a single \(\sigma(\cdot)\) application.

---

## ASCII sketch of block indices

Rows = presynaptic \(s\), columns = postsynaptic \(t\) (conceptual 16×16 **mask** \(M\), not drawn to scale):

```text
        t=0..15  (targets: L23_* .. L6_*)
s=0..15
(sources)
```

Non-zero blocks \((s,t)\) form the **support** of the population graph; full heatmaps are in [`brain_data_extraction/plots/connectivity_heatmap.png`](../plots/connectivity_heatmap.png) and related figures from [`brain_data_extraction/scripts/visualize_blueprint.py`](../scripts/visualize_blueprint.py).

---

## Next implementation steps (Part III code, not done here)

1. Load `biological_blueprint.csv`, build \(P_{\text{density}}\), \(\mu_{\text{weight}}\), \(\mu_{\text{dist}}\) as \(16\times 16\) tensors indexed by `(src_bin, tgt_bin)`.
2. Build mask \(M_{st}\) from \(\tau\) or top-\(k\).
3. Instantiate per-block parameters \(\Theta^{(s\to t)}\) only where \(M_{st}=1\); apply \(\sigma_s\) and optional init scaling from \(\mu_{\text{dist}}\).
4. Wire \(B u_t\) into segment \(b=4\) (L4_PC); attach readout \(C\) to segment \(b=8\) (**L5_PC Biological Readout**).
