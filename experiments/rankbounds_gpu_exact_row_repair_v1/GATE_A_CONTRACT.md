# Gate-A replay agreement contract

## Decision

Gate A is **PASS** for the local routed-DOWN scope on the authenticated
one-token layer-38-to-39 trace. The decision is recorded in
`runs/gate_a/gate-a-20260802-01/summary.json`.

The contract was frozen before this experiment evaluated the source run-07
telemetry. Its frozen artifact SHA-256 is
`a3ed2ba4e4afbe56445fb2220b3099b18236d8491ed551d6a39a4d346fcfabb8`.
The template explicitly names `genuine-20260802-07` as a forbidden tolerance-
tuning input and prohibits post-failure retuning. The binary acceptance levels
are design criteria by operation class, not fitted maxima from run-07.

The freeze/evaluation ordering is preserved by local UTC provenance and code
paths, but it is not an externally timestamped preregistration. That
self-attested chronology limitation is retained in the final evidence boundary.

This is a new evaluation of authenticated diagnostic measurements under a new
frozen contract. The source result remains labelled pre-Gate-A and false in
the immutable source directory; it was not edited or silently relabelled.

## Pinned execution semantics

- Model: Q8_0, SHA-256
  `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`.
- Trace manifest: SHA-256
  `915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee`.
- llama.cpp: `0e4a0362239713ea95a6864a17a8de4b0ad90d62`.
- Captured backend: single-thread CPU, Q8_0-by-Q8_0 AVX2/FMA dot,
  CPU repack disabled, round-to-nearest ties-to-even, FTZ=false, DAZ=false.
- Captured routed values, routing weights, aggregation nodes, residual adds,
  and layer-boundary stored words are float32.
- Layer-39 K/V cache storage is binary16.
- Expert slots are consumed in authenticated `ffn_moe_topk` order. The seven
  routed ADD nodes are a left fold over slots 0 through 7.
- The backend then computes `float32(routed + shared_gated)` followed by
  `float32(moe_output + pre_moe_residual)`.

## A-priori agreement tests

Each of 67 authenticated continuous-replay boundaries is assigned thresholds
by operation. Every record must satisfy normalized RMS, relative L2, and
scale-normalized maximum-error limits and its independent gross semantic
sentinel. Missing or nonfinite metrics fail; they are never converted to zero.

The main binary thresholds are:

| Operation class | normalized RMS | relative L2 | scaled max |
| --- | ---: | ---: | ---: |
| Q8/linear matmul (`MUL_MAT`, `MUL_MAT_ID`) | 2^-5 | 2^-5 | 2^-4 |
| ADD/VIEW/ROPE/basic normalization | 2^-6 | 2^-6 | 2^-5 |
| GLU/MUL | 2^-6 | 2^-5 | 2^-5 |
| SOFT_MAX | 2^-8 | 2^-6 | 2^-6 |

The complete per-operation map is in `config/gate_a.json`. Result: 67/67
boundaries passed. The continuous selected-expert set must match. Continuous
ranking order is diagnostic because runtime/replay aggregation is deliberately
fixed to the authenticated captured order.

## Cache-forward alignment

The required artifact
`artifacts/cache_forward_alignment.json` was genuinely rebuilt from the model,
authenticated trace, and source continuous suffix tape. Prior binary16 cache
rows remain constants; the current K/V row is replaced by its unrounded
continuous float64 value. An independent attention forward checks current K,
current V, logits, probabilities, pregate, gated heads, and projected output.

Artifact SHA-256:
`a4514f28ce29a2a1512425f33e2aa73d4152f925d0175d8a0dd29badf0ffe7e8`.
All 7/7 boundaries passed. The actual backend K and V cache words also equal
the ties-to-even binary16 conversion of the captured pre-store float32 values
bit-for-bit.

## Authorization boundary

PASS authorizes use of authenticated `x_down`, selected IDs/order, routing
weights, ordered `z` components, routed aggregate, post-add float32 hidden
words, and the declared continuous local replay quantities for layers 38 and
39. It does not authorize complete-vocabulary replay, VJP correctness,
authoritative sparse-Q8 row-kernel equality, Grade B2/C row sealing, or
held-out access. Those require their own later gates.

## Reproduction

From the repository root on Windows:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File experiments\rankbounds_gpu_exact_row_repair_v1\scripts\verify_inputs.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File experiments\rankbounds_gpu_exact_row_repair_v1\scripts\freeze_gate_a_contract.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File experiments\rankbounds_gpu_exact_row_repair_v1\scripts\build_cache_alignment.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File experiments\rankbounds_gpu_exact_row_repair_v1\scripts\run_gate_a.ps1
```

The cache builder and evaluator fail closed: a missing alignment artifact
produces an explicit `BLOCKED` decision and a reproduction record, never a
null or implicit pass.
