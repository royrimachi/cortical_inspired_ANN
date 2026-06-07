# V2 Mathematical Physics: Cortically Gated Residual GRU

This document is a formal mathematical translation of the V2 recurrent core, grounded in the actual tensor operations in code. The target is thesis-level rigor while remaining implementation-faithful.

## 1. Neurobiological mapping and structural invariants

### 1.1 State space

At each time step \(t\), the recurrent state is
\[
h_t \in \mathbb{R}^{B \times H},
\]
where \(B\) is batch size and \(H\) is total units in the stitched cortical column state.

In code, \(H\) comes from topology artifacts (`topo.H`) and the state is stored as dense tensors with contiguous bin slices.

### 1.2 Morphological connectome prior

V2 starts from block-wise biological weights loaded from preparation artifacts:

- `topology.pt` (bin layout, masks, signs)
- `w_bio_blocks.pt` (block dictionary)

These are stitched into a dense matrix
\[
W_{\mathrm{bio}} \in \mathbb{R}^{H \times H},
\]
with row = target unit, column = source unit.

### 1.3 Topological invariant mask

A dense structural mask
\[
M \in \{0,1\}^{H \times H}
\]
is built from active anatomical pathways. Entries \(M_{ij}=0\) represent anatomically disallowed connections and must remain zero in effective weights.

### 1.4 Dale sign map

A source-column Dale map
\[
\Sigma \in \{-1,+1\}^{H \times H}
\]
is built so each source column segment inherits the excitatory/inhibitory sign of its source bin:
\[
\Sigma_{ij} = \mathrm{sign}(\mathrm{src\_bin}(j)).
\]

This is not a diagonal matrix in implementation; it is constant along rows for each source column block.

### 1.5 Additional fixed structures

- Fan-in row scale \(s \in \mathbb{R}^H\) (optional), applied to preactivations.
- Column masks for PV, SST, VIP, PC source groups.
- Leak coefficients
\[
\alpha \in \mathbb{R}^H
\]
from class/bin-specific membrane-time modeling.

## 2. Synaptic synthesis pipeline (exact code order)

The recurrent gate stacks are instantiated as:
- `gates_r` using \(W_{\mathrm{bio}}\),
- `gates_z` using a clone of \(W_{\mathrm{bio}}\),
- `gates_h` using another clone.

Thus each gate has independent plasticity parameters, while sharing the same structural prior.

For each stack, trainable parameter:
\[
\Delta\Theta \in \mathbb{R}^{H \times H}.
\]

Code computes:
\[
P = \lambda \cdot \mathrm{softplus}(\Delta\Theta)\odot \Sigma,
\]
\[
W_{\mathrm{eff}} = M \odot (W_{\mathrm{bio}} + P).
\]

Important code-faithful notes:

1. **Mask placement**: \(M\) multiplies the full sum (bio + plastic), so disallowed entries stay exactly zero.
2. **Softplus role**: \(\mathrm{softplus}(\Delta\Theta)\ge 0\) enforces nonnegative magnitude for the plastic term before Dale sign is applied by \(\Sigma\).
3. **Dale application**: sign enters the plastic term via \(\Sigma\), not via an outer post-multiplication of \(W_{\mathrm{eff}}\).
4. **Fan-in normalization**: optional row scaling is applied to preactivations after projection:
\[
\mathrm{pre} \leftarrow \mathrm{pre} \odot s.
\]
It is not implemented as elementwise scaling inside \(W_{\mathrm{eff}}\).

Projection with source-group column mask \(m_{\mathrm{col}}\in\{0,1\}^H\):
\[
\mathrm{pre}(h;m_{\mathrm{col}}) = h \cdot (W_{\mathrm{eff}}\odot m_{\mathrm{col}}^{\top})^{\top}.
\]

## 3. Per-step dynamics in `CorticallyGatedResidualGRUCell`

Let \(h\equiv h_{t-1}\).

### 3.1 Reset-like gate \(r_t\) (PV-routed)
\[
\mathrm{pre}_r = \mathrm{Proj}_r(h; m_{\mathrm{pv}}),\quad
r_t = \sigma(\mathrm{pre}_r + b_r).
\]

Interpretation: fast inhibitory control of recurrent carry-through via PV-routed source columns.

### 3.2 Update gate \(z_t\) via SST-VIP antagonism
\[
g_{\mathrm{sst}} = \mathrm{Proj}_z(h; m_{\mathrm{sst}}),\quad
g_{\mathrm{vip}} = \mathrm{Proj}_z(h; m_{\mathrm{vip}}),
\]
\[
z_t = \sigma(g_{\mathrm{sst}} - g_{\mathrm{vip}} + b_z).
\]

#### Sign algebra and disinhibition (explicit)

Define these as local equivalent hyperpolarizing current vectors under inhibitory-dominant SST/VIP pathways:
\[
g_{\mathrm{sst}} \le 0,\quad g_{\mathrm{vip}} \le 0
\]
(componentwise, as a modeling interpretation of inhibitory channel contributions).

Then
\[
g_{\mathrm{sst}} - g_{\mathrm{vip}}
= (-a)-(-b)= -a+b.
\]
So the \(-g_{\mathrm{vip}}\) term is an **algorithmic disinhibition operator**: stronger VIP contribution reduces net inhibitory effect in the gate preactivation. In biological wording, VIP suppresses SST’s capacity to suppress pyramidal drive; in the reduced-coordinate code, that appears as subtraction of a negative inhibitory-equivalent current.

This does not violate Dale constraints in the weight synthesis: Dale constraints apply to signed source-channel contributions at weight construction; the subtraction is a downstream circuit-level combination of two projected channels.

### 3.3 Candidate state \(\tilde h_t\) (PC-routed + thalamic drive)

\[
h_{\mathrm{masked}} = r_t \odot h,
\]
\[
\mathrm{pre}_h = \mathrm{Proj}_h(h_{\mathrm{masked}}; m_{\mathrm{pc}}),
\]
\[
\tilde h_t = \tanh(\mathrm{pre}_h + \mathrm{drive}_t + b_h).
\]

Here `drive_t` comes from thalamic projection in the outer model unroll.

### 3.4 Residual leaky update

\[
\Delta h_t = z_t \odot \tilde h_t - (1-r_t)\odot h,
\]
\[
h_t = h + \alpha \odot \Delta h_t.
\]

This is exactly the implemented order.

## 4. Temporal integration vs canonical engineering GRU

A common GRU form is:
\[
h_t^{\mathrm{GRU}} = (1-z_t)\odot h_{t-1} + z_t\odot \tilde h_t.
\]

V2 instead uses explicit residual/leak integration:
\[
h_t = h_{t-1} + \alpha\odot\left[z_t\odot\tilde h_t - (1-r_t)\odot h_{t-1}\right].
\]

So carry/decay is mediated through \(r_t\) and \(\alpha\), not only \(z_t\). This aligns implementation with a leak-scaled, population-level dynamical update.

## 5. Trainable parameters and structural boundaries

### 5.1 Trainable

- Gate plasticity matrices:
  \[
  \Delta\Theta_r,\Delta\Theta_z,\Delta\Theta_h \in \mathbb{R}^{H\times H}
  \]
- Biases \(b_r,b_z,b_h\in\mathbb{R}^H\)
- Thalamic projection \(W_{\mathrm{in}}\) (row-masked and clamped post-step)
- Readout linear head parameters

### 5.2 Fixed / constrained by structure

- \(W_{\mathrm{bio}}\) buffers from artifacts
- Structural mask \(M\)
- Dale sign map \(\Sigma\)
- Column-group routing masks (PV/SST/VIP/PC)
- Leak coefficients \(\alpha\)
- Topology slices and bin layout

### 5.3 What “biological loyalty” means here

V2 is biologically constrained in topology/sign/routing priors and in leak-structured recurrent update. It is not a full biophysical simulator of spikes/ion-channel dynamics. It is a structurally bound rate-based approximation with trainable plasticity around a biological prior.

## 6. Code-faithfulness appendix

### 6.1 Equation to code map

- \(W_{\mathrm{bio}},M\) assembly:
  - `stitch_block_dict_to_dense(...)` in `src/nn_model/v2/stitch.py`
- \(\Sigma\) build:
  - `build_sigma_dense(...)` in `src/nn_model/v2/stitch.py`
- \(W_{\mathrm{eff}}\):
  - `DenseGateStack.effective_W()` in `src/nn_model/v2/dense_gates.py`
- Fan-in row scaling:
  - `build_fan_in_row_scale(...)` and `project(...)` in `dense_gates.py`
- Gate projections and recurrent update:
  - `CorticallyGatedResidualGRUCell.forward(...)` in `src/nn_model/v2/cortical_gru_cell.py`
- Thalamic drive injection and unroll:
  - `PMNISTBioModel.forward(...)` in `src/nn_model/v2/task_model.py`

### 6.2 Known approximations (explicit)

1. **Synaptic population collapse**  
   The model does not simulate \(N\times p\) individual spiking neurons with Hodgkin-Huxley dynamics. It uses dense continuous-valued state evolution where \(h_t\) represents a population-level latent activity vector under structural cortical constraints.

2. **Circuit channel reduction in \(z_t\)**  
   The SST-VIP interaction is represented as a reduced antagonistic algebra \(g_{\mathrm{sst}}-g_{\mathrm{vip}}\), not as an explicit multi-neuron microcircuit simulator.

3. **Spatial/output pooling abstraction**  
   Task output is produced by a standard linear readout (`LaminarReadout`) over selected laminar slices (L23_PC + L5_PC), replacing full downstream motor/perceptual biological output circuitry with a supervised classifier head.

4. **Sequence-task abstraction**  
   p-MNIST input is a machine-learning benchmark drive, not a direct sensory biophysical acquisition process.

