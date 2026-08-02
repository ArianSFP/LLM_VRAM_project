# Exact-row repair experiment report

## Executive verdict

Within the authenticated scope—one token at layers 38 and 39—the proposed
row-sealing cascade is **economically ineffective**. Every one of the 2,048
coordinates remains ambiguous at expert, routed-aggregate, post-residual, D4,
and D6 stages. The best measured screening point, `B512:float16_upward`, moves
`6,348,880` logical bytes per layer, or `1.009117x` the authenticated complete
six-bit residual baseline. Exact fallback repairs every coordinate and yields
an exact continuous mixed vector, with zero containment failures and zero
continuous false seals.

The primary all-layer verdict is **SCIENTIFICALLY BLOCKED**, not because a
failure was hidden, but because authenticated coverage ends at layers 38 and
39, K=2 was not forward-executed from the repaired layer-38 state, and the
deployable GPU Grade-C kernels have not yet run. No all-40-layer, validation,
or held-out result is inferred from this smoke test.

## Provenance and evidence boundary

- Source: `agent/rankbounds-k2-signed-directional-v1` at
  `fcf0b706247e6b8937b57bd8d117ddf7c4916a54`.
- The earlier documented freeze `ae5a9b045c56b1c15688aa7bb64c6414aa2582fa`
  is an ancestor, not the resolved branch head.
- Model: 36,903,140,320-byte GGUF with SHA-256
  `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`.
- GGUF geometry was independently parsed: GGUF v3, 40 MoE layers, 256 routed
  experts/layer, top-8 routing, hidden width 2,048, expert intermediate width
  512, and Q8_0 DOWN tensors with logical expert rows `[2048, 512]`.
- Trace manifest SHA-256:
  `915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee`.
  It authenticates 174 callback records / 21,111,260 bytes and five
  callback-invisible replay inputs / 5,152 bytes. The instrumentation audit is
  15/15 exact with maximum absolute, relative, and ULP errors all zero and no
  dropped records. Seven enabled-arm comparisons can be rerun from retained
  payloads; the remaining disabled-arm claims are authenticated source-artifact
  observations because their raw payloads were not retained.
- Offline CPU arithmetic in this experiment is labelled Grade A/B reference
  work. It is not assigned to the intended runtime.

## Gate decisions

| Gate or verdict | Result | Scope |
|---|---:|---|
| Gate-A replay | **PASS** | 67/67 declared replay boundaries; zero failures |
| Cache-forward alignment | **PASS** | 7/7 boundaries; artifact SHA `a4514f28ce29a2a1512425f33e2aa73d4152f925d0175d8a0dd29badf0ffe7e8` |
| Gate B, layer-39 continuous | **PASS** | Grade B1; 2,048 rows accounted for and exact continuous mixed vector |
| Gate B, backend fallback diagnostic | **PASS** | Grade A captured words plus pinned offline CPU row-kernel audit; not deployable Grade C |
| Gate C, K=2 continuity | **BLOCKED** | Layer 39 was independently loaded from the trace |
| Routed-aggregate sealing | **INEFFECTIVE** | `f=1` at all tested widths/encodings |
| Post-residual sealing | **INEFFECTIVE** | adding `z` seals no rows |
| Signed cancellation refinement | **NO_USEFUL_RETURN** | D4/D6 shrink radii but seal no rows and save no traffic |
| GPU-only exact-row repair | **BLOCKED** | Grade-A PyTorch CUDA pilot complete; custom directed Grade-C kernels absent |
| Static storage trade | **NO_USEFUL_RETURN** | 10.6644 GiB candidate storage with negative runtime-byte savings |
| Primary verdict | **SCIENTIFICALLY BLOCKED** | all-layer/K=2/GPU Grade-C claims unavailable; local two-layer result is economically ineffective |

Gate A used the contract frozen before its acceptance run. The chronology is
locally self-attested rather than externally preregistered; observed run-07
errors did not set its tolerances.

## Direct answers to the required questions

1. **Did Gate A pass under an a-priori contract?** Yes: `PASS`, 67/67
   boundaries. The contract freeze is locally self-attested and its limitation
   is retained.
2. **Was cache-forward alignment established?** Yes: `PASS`, 7/7 boundaries,
   including current key/value and downstream attention quantities.
3. **Actual stored DOWN-layer output dtype?** `float32`.
4. **Can exact Q8 sparse rows reproduce the backend bit-for-bit?** The pinned
   offline native CPU reference can: 16/16 selected expert vectors and
   32,768/32,768 coordinates match, plus 6/6 routed/add vectors. The intended
   GPU kernel has not yet established this, so Grade C remains blocked.
5. **R0 f for each observed layer?** Layer 38: `1.0`; layer 39: `1.0` for every
   block width and norm encoding.
6. **f after routed aggregation?** Layer 38: `1.0`; layer 39: `1.0`.
7. **f after authoritative residual addition?** Layer 38: `1.0`; layer 39:
   `1.0`. Adding `z` seals zero coordinates.
8. **f after D4?** `1.0` in both layers.
9. **f after D6?** `1.0` in both layers.
10. **Rows requiring full Q8 fallback?** 2,048 per layer, 4,096 across the two
    observed layers. In the cumulative residual format the final Q8 band is
    2,097,152 bytes/layer; reconstructing complete Q8 rows corresponds to
    8,912,896 bytes/layer including Q8_0 block scales.
11. **Hardest layers?** Both tie at `f=1`; layer 39 has slightly worse median
    B32 D6 slack (`-0.03908` versus `-0.03707`) and is marginally harder by
    clearance.
12. **Entire layers requiring zero fallback?** 0/2 (`0%`).
13. **Improvement sources?** Routed aggregation, residual addition, signed D4,
    signed D6 each reduce `f` by exactly zero. In the L39 B32 exact-block
    pilot there is no early sealing: every policy needs all 128 expert/block
    units; continuous `f` reaches zero only after the complete payload, whose
    stored word is not the pinned backend word.
    Diagnostic B32 mean cancellation gains are `6.9801x` within-block,
    `3.8561x` cross-block, `2.7835x` cross-expert, and `80.1465x` total. These
    oracle gains were not used to narrow deployment intervals.
14. **How often is the centre in the wrong rounding cell?** At the audited B32
    float32-upward H point: 4,096/4,096 coordinates at each of R0, D4, and D6
    (`100%`).
15. **How often is only the bound too wide?** 0/4,096 at that audited point;
    the centre, not merely radius looseness, is the limiting problem.
16. **Best block width?** `512` with upward-contained float16 norms. It wins on
    complete traffic, not on ambiguity; all widths have `f=1`.
17. **p50/p95 proof/repair bytes?** With one smoke token, both are 6,348,880
    logical bytes/layer and 12,697,760 bytes for the two observed layers.
    All-40-layer p50/p95 values are unavailable. A non-scientific linear
    extrapolation is 253,955,200 bytes/token.
18. **Ratio to complete six-bit residual?** `1.009117` at both p50 and p95 in
    the observed scope. The authenticated baseline is 6,291,520 bytes/layer
    and 251,660,800 bytes/40 layers.
19. **Ratio to complete Q8 DOWN?** `0.712325`; Q8 is 8,912,896 bytes/layer and
    356,515,840 bytes/40 layers for the eight selected experts.
20. **4-KiB page amplification?** Low, because every row survives: each 2 MiB
    signed band has `1.003906x` read amplification; total modeled physical
    traffic is 6,352,896 bytes/layer versus 6,348,880 logical bytes.
21. **Useful runs or tiles?** The ambiguity set is one contiguous run of 2,048
    rows; every 32/64/128-row tile is fully occupied. This is ideal locality
    but provides no sparse-read saving.
22. **Activation codebooks?** Not run. The conditional trigger was false:
    D4/D6 did not reduce ambiguity or row traffic.
23. **Static storage?** The best screening candidate uses 10.6643677 GiB:
    about 3.125076 GiB resident Q2/base data, 7.500229 GiB split residual data,
    and 0.039063 GiB norm metadata. It saves no runtime bytes.
24. **Are mixed hidden vectors exact?** Yes under the tested Grade-B1
    continuous contract at all 60 layer/width/encoding operating points. The
    separately pinned backend fallback diagnostic also matches captured words.
25. **Containment failures?** Zero in the genuine smoke and exact-block audit.
26. **False seals?** Zero continuous false seals. In the L39 B32 exact-block
    pilot, continuous words disagree with captured backend words for every row
    after all blocks,
    correctly demonstrating that the continuous contract cannot be promoted
    to Grade C without the pinned backend arithmetic.
27. **Does K=2 work without an exact-state reset?** Not established. Both
    layers repair independently, but the repaired layer-38 vector was not fed
    through a callable layer-39 forward replay; Gate C is `BLOCKED`.
28. **Does it scale to all 40 layers?** Not scientifically tested. Expansion
    stopped under the stated stop rules because every row survived through D6
    and the best traffic already exceeded the full six-bit stream.
29. **Suitable for GPU-only implementation?** Architecturally expressible as
    the six specified fused GPU stages, but this sealing operating point is not
    economically suitable. A full-fallback GPU path may still be useful as a
    lossless-compression baseline, not as evidence for sparse repair.
30. **Most fruitful next experiment?** Benchmark lossless GPU reconstruction
    of the complete residual stream against direct Q8 streaming, with dynamic
    Q8 activation quantization and exact backend accumulation order. The
    current evidence does not justify more trace capture for this sealing rule.

## Arithmetic and exact-row contract

The pinned reference is llama.cpp commit
`0e4a0362239713ea95a6864a17a8de4b0ad90d62`: Q8_0 weights multiplied by
dynamically quantized Q8_0 activations, AVX2/FMA/F16C, one thread, no CPU
repack, round-to-nearest-even, FTZ/DAZ disabled. Expert results are multiplied
by routing weights in float32, reduced by a seven-add left fold in captured
selected-expert order, combined as `(routed + shared)` in float32, then added
to the residual in float32. Computing `low_bit_dot + residual_dot` is not
treated as bit-identical to that authoritative Q8 row operation.

## Cancellation, refinement, and traffic

At B512 the mean diagnostic within-block gaps are 29.2324x (L38) and 29.3321x
(L39); cross-block gain is 1 by construction; cross-expert gains are 2.7154x
and 2.8515x; total gains are 85.4897x and 88.0146x. At B1, exact coefficient
magnitudes expose 15.0980x and 15.5131x cross-block cancellation. D4 and D6
reduce median radius/slack magnitude by about 4.03x and 4.20x successively
(about 16.94x overall), but do not move any coordinate into a unique float32
rounding cell.

All exact-block policies at B32—including the diagnostic oracle—fetch all
128 expert/block units per row, or 3,072 residual-symbol bytes per coordinate.
Thus exact-block refinement reaches the complete six-bit payload rather than a
sparse subset.

## Validation discipline and confidence intervals

No validation operating point was frozen and held-out data was never opened.
The reported `B512:float16_upward` point is a smoke-screening minimum only.
Required bootstrap code ran 2,000 whole-sequence replicates with seed
`20260802`; because the available data contain one sequence, every replicate
is identical and the resulting zero-width intervals do not quantify language
population uncertainty.

## GPU status

The authenticated L38/L39 package ran on an NVIDIA A100-SXM4-80GB with PyTorch
2.8.0+cu128. The diagnostic assigns all expert matrix/vector arithmetic to
CUDA; its own audit reports no NumPy/CPU expert arithmetic. It reproduces the
offline geometry (`f=1` through D6), accounts for every fallback row, and has
zero nominal-continuous mixed-vector mismatches. Observed diagnostic timings
include 295.670 ms initial H2D staging, 2.321 ms Q8 scale decode, 26.949 ms to
construct the complete continuous-Q8 fallback, and 0.990 s total process
elapsed time. These are PyTorch multi-kernel measurements, not production
throughput.

This pilot is not a directed interval certificate: its float64 reductions plus
one `nextafter` have not proved outward rounding. More decisively, its nominal
continuous Q8 construction differs from captured backend words in 32,767 of
32,768 selected-expert coordinates, 4,096/4,096 aggregate words, and
4,096/4,096 hidden words.
That expected arithmetic-contract diagnostic confirms that Grade C requires a
GPU implementation of dynamic-Q8 activation quantization and the exact pinned
backend accumulation order. The production contract remains in
`GPU_EXECUTION_MODEL.md`.

## Reproducibility

The available-scope pipeline is checkpointed under `runs/`. The final analysis
contains 22 SVG plots (18 observed and four explicit unavailable-status plots)
and a hash manifest. The latest deterministic suite reports `71 passed`. All
caches,
temporary files, native build products, outputs, and plots are contained below
this experiment directory, except for one recorded initial native-build ccache
incident; the build was then isolated and rebuilt cleanly. Final after-hashes
pass for all four protected source trees, the local and remote model, and the
trace. The broader repository comparison fails closed because a concurrent
sibling task changed tracked files under `rankbounds_k2_gate_a_authorized_v1`.
Those paths are not protected inputs or outputs of this experiment, but the
user's global isolation rule makes the incident blocking. See
`NO_UPSTREAM_MODIFICATIONS.md` and `provenance/isolation_comparison.json`.
