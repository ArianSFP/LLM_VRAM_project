# Data, Experiments, and Tests

## 1. Real Q8 weight interface

Implement a source-preserving GGUF adapter exposing:

```python
class Q8ExpertWeightStore(Protocol):
    def tensor_metadata(self, layer, expert, projection): ...
    def raw_codes_and_scales(self, layer, expert, projection): ...
    def dequantized_matrix(self, layer, expert, projection, dtype): ...
    def base_and_residual(self, layer, expert, projection, codec): ...
```

The adapter must record tensor names, shapes, quantization type, block geometry, offsets, encoded bytes, and hashes.

## 2. Real activation trace

One token-layer record needs:

```text
sample_id
sequence_id
token_position
prompt_domain
context_length
layer
x_gu                  [d]
selected_experts      [k]
routing_weights       [k]
gate_reference        [k,m]
up_reference          [k,m]
swiglu_reference      [k,m]
down_reference        [k,d]
aggregate_reference   [d]
```

Optional but useful:

```text
base_gate_output
base_up_output
base_down_output
core_residual
shared_expert_output
backend kernel identifiers
```

## 3. Capture sizes

Use staged real traces:

### Pilot

- at least 8 diverse sequences;
- at least 256 committed tokens total;
- all 40 layers;
- all eight selected experts;
- sequence-held-out evaluation.

### Main run

- target at least 2,048 committed tokens across diverse prompts;
- enough samples for each branch and difficult layer;
- record expert coverage and branch support.

If storage is limiting, shard by layer and sequence. Never replace missing real samples with random activations in the scientific tables.

## 4. Primary metrics

\[
u_g(r,q),\quad
u_u(r,q),\quad
u_d^{\mathrm{expert}}(r,q),\quad
u_d^{\mathrm{aggregate}}(r,q).
\]

Also report:

- complete gate-vector seal rate;
- complete up-vector seal rate;
- both gate/up sealed per expert;
- complete aggregate-down seal rate;
- first-sealing stage;
- interval radius in ULPs;
- sealing clearance;
- coefficient/tail/arithmetic error shares;
- branch occupancy and selector regret;
- exact fallback rows and bytes.

## 5. Rank, precision, and codec sweep

Gate/up cumulative ranks:

\[
0,4,8,16,32,64.
\]

Down cumulative ranks:

\[
0,4,8,16,32.
\]

Coefficient precision:

\[
4,8,16,32\text{ bits}.
\]

Base codecs:

- high2 truncation;
- high2 centred;
- optional four-level exact-residual.

## 6. Byte model

For every sample and stage:

\[
B_{\mathrm{total}}
=
B_{\mathrm{basis}}
+
B_{\mathrm{coeff}}
+
B_{\rho}
+
B_{\mathrm{preview}}
+
B_{\mathrm{exact\ rows}}.
\]

Report projected serialized and blocking time at 20, 50, and 60 GB/s and overfetch factors 1.0, 1.1, 1.25, and 1.5.

## 7. Compute/timing metrics

Count and, where possible, benchmark:

- activation projection MACs;
- coefficient correction MACs;
- bound evaluation;
- rounding-cell checks;
- branch selection;
- unresolved-row compaction;
- exact residual-row dot products;
- CPU metadata preparation;
- H2D transfer and synchronization;
- wall time per stage.

Separate measured times from analytical estimates.

## 8. Tests

Synthetic tests remain mandatory for correctness only:

- path orthogonality;
- exact Q8 base/residual reconstruction on toy blocks;
- decomposition identity;
- Cauchy–Schwarz containment;
- metadata error containment;
- rounding-cell ties and subnormals;
- zero false-positive seals;
- exact fallback equality;
- routed aggregate containment.

Scientific conclusions must use real Qwen matrices and real Qwen activations.

## 9. Blocking failures

A valid run requires:

```text
q8_reconstruction_mismatches == 0
soundness_violations == 0
fallback_mismatches == 0
nonfinite_intervals == 0
```

## 10. Output directory

Every run emits:

```text
config_resolved.yaml
environment.json
model_inventory.csv
trace_coverage.csv
summary.json
tables/
plots/
REPORT.md
soundness_failures.csv
hard_cases.csv
```

Generate every mandatory table specified in `05_DIAGNOSTIC_TABLES.md`.
