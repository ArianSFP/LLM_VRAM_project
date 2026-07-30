# Tree and Training Specification

## 1. Initial topology

For each layer:

### Gate/up

One tree shared by gate, up, and all selected experts receiving the same input activation.

```text
global rank-4 trunk
  ├─ one of four additional rank-4 branches
  │    ├─ one of two additional rank-8 leaves
  │    └─ one of two additional rank-8 leaves
  └─ ...
```

Cumulative ranks:

\[
4\rightarrow8\rightarrow16.
\]

### Down

One structurally shared tree per layer. Select a path independently for each selected expert’s exact SwiGLU intermediate.

## 2. Orthogonality

Require orthogonality along each path only.

Root:

\[
U_0^\top U_0=I.
\]

Branch \(c\):

\[
U_{1,c}^\top U_{1,c}=I,
\qquad
U_0^\top U_{1,c}=0.
\]

Leaf \((c,l)\):

\[
U_{2,c,l}^\top U_{2,c,l}=I,
\]

\[
[U_0\;U_{1,c}]^\top U_{2,c,l}=0.
\]

Siblings may overlap.

## 3. Real training data only

Train scientific codebooks using genuine Qwen trace records. Split by sequence:

- 70% train;
- 15% validation;
- 15% test.

Do not use test activations, expert IDs, or reference outputs in basis construction, branch assignment training, metadata calibration, or stop-rule tuning.

Because expert use is skewed, report both:

- occurrence-weighted metrics;
- expert-balanced metrics.

## 4. Required fixed-basis baselines

1. activation PCA;
2. residual SVD;
3. joint greedy fixed basis;
4. flat codebook of unrelated bases;
5. hierarchical tree.

The tree must beat fixed bases after including metadata, selector, and exact-row costs.

## 5. Training objective

For sample \(t\), projection \(M\), and node \(v\):

\[
J_{t,M}(v)
=
B_{\mathrm{metadata}}(v)
+
B_{\mathrm{fallback}}(t,M,v)
+
\lambda_{\mathrm{compute}}C_{\mathrm{rank}}(t,M,v).
\]

Assign:

\[
v_t^*=\arg\min_vJ_{t,M}(v).
\]

Use actual reference rounding and exact-row fallback to form labels.

## 6. Training procedure

### Global trunk

1. Candidate pool from activation PCA, residual SVD, and random orthogonal controls.
2. Greedily choose four directions minimizing validation fallback bytes.
3. Re-orthogonalize after each selection.

### Branches

1. Remove trunk components.
2. Initialize four clusters from normalized real activation directions.
3. Train rank-4 extension per branch.
4. Reassign each sample to the lowest measured cost branch.
5. Alternate update/reassignment until validation cost stops improving.

### Leaves

1. Use samples still expensive at cumulative rank 8.
2. Split each branch into two leaves.
3. Train rank-8 extension per leaf.
4. Reassign and validate.
5. Prune unsupported or useless leaves.

## 7. Selectors

Implement:

- `oracle`: full counterfactual branch evaluation;
- `projection_only`: captured activation energy;
- `preview`: compact tile-level predicted fallback cost;
- optional `learned`: imitate oracle only after direct selectors work.

Report byte regret and branch accuracy relative to oracle.

## 8. Precision and base-codec sweeps

Coefficient metadata:

\[
q\in\{4,8,16,32\}.
\]

Base codec:

- `high2_trunc`;
- `high2_centered`;
- optional four-level exact-residual codec.

The prototype may decode compressed metadata to float32 while accounting for encoded bytes.

## 9. Stop rule

At each stage compare:

\[
C_{\mathrm{next\ rank}},
\quad
C_{\mathrm{more\ coefficient\ precision}},
\quad
C_{\mathrm{exact\ unresolved\ rows}}.
\]

Choose the lowest predicted cost. Always show oracle action results offline so the stop-policy ceiling is known.

Do not add rank 32 to the production candidate tree until rank 16 is measured against exact-row fallback.
