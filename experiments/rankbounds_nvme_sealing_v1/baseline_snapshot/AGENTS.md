# AGENTS.md — Real-Qwen Rank-Bound Codebook Prototype

## Mission

Build an offline-first but **real-Qwen-first** evaluator that measures whether streamed rank-band metadata can certify exact rounded outputs of Qwen3.6-35B-A3B Q8 routed-expert linear projections, with exact residual-row fallback for unresolved rows.

Primary statistics:

\[
u_g(r,q),\qquad u_u(r,q),\qquad
u_d^{\mathrm{expert}}(r,q),\qquad
u_d^{\mathrm{aggregate}}(r,q).
\]

Here \(r\) is cumulative basis rank and \(q\) is coefficient-metadata precision.

## Real-model-first policy

1. Use the local **Qwen3.6-35B-A3B Q8** GGUF as the scientific weight source.
2. Do not silently substitute MXFP4, Q6, Q4, BF16, another Qwen generation, or a toy MoE.
3. Synthetic matrices are allowed only in unit tests and controlled sanity experiments.
4. Random-activation sealing rates must never be presented as representative of Qwen.
5. Real sealing statistics require genuine model activations and genuine selected experts.
6. If the Q8 model or activation trace is unavailable, implement the blocked stage, write `BLOCKED_REAL_QWEN.md`, and do not fabricate results.

## Correctness rules

1. Never seal a coordinate unless a sound interval lies wholly inside one target-format rounding cell.
2. Every interval must contain the declared reference output.
3. Branch selection may affect efficiency only; it must never authorize a seal.
4. Exact residual-row fallback must reproduce the declared reference rounded output.
5. Preserve the source Q8 codes and scales. Do not create the Q8 target by requantizing a floating-point approximation.
6. The Q8FP2 base/residual decomposition must reconstruct the Q8 target exactly under the chosen weight contract.
7. Keep arithmetic semantics explicit. Do not silently equate NumPy, PyTorch, CUDA, GGML, or llama.cpp reductions.
8. Implement mathematical-reference mode before claiming backend-bit-exact mode.
9. Use deterministic seeds, sequence-level data splits, hashes, and machine-readable outputs.
10. Any soundness violation is a blocking failure.

## Default target geometry

Verify from the GGUF rather than hard-coding, but expect:

- layers \(L=40\);
- routed experts/layer \(E=256\);
- active experts/token/layer \(k=8\);
- hidden width \(d=2048\);
- expert width \(m=512\);
- gate/up shape \(m\times d\);
- down shape \(d\times m\).

## First-prototype boundary

Rank-bound only:

- routed-expert gate projection;
- routed-expert up projection;
- routed-expert down projection;
- exact-weighted aggregation of routed down outputs.

Keep authoritative/resident for the first implementation:

- router and routing weights;
- normalization;
- attention or Gated DeltaNet;
- KV/recurrent state updates;
- shared expert;
- SiLU and elementwise product;
- residual addition.

Gate/up outputs are explicit materialized machine values under the prototype contract before exact SiLU.

## Required workflow

1. Read all specifications.
2. Inspect repository, hardware, GGUF, and backend; write `STATUS.md`.
3. Run small mathematical unit tests.
4. Inventory genuine Q8 tensors and validate exact base/residual reconstruction.
5. Capture or load genuine Qwen activations and reference outputs.
6. Validate offline reference reproduction against the capture.
7. Implement fixed-basis baselines.
8. Train the tree on real train traces only.
9. Evaluate on sequence-held-out validation/test traces.
10. Produce every mandatory diagnostic table in `05_DIAGNOSTIC_TABLES.md`.
11. Record limitations and blockers without substituting synthetic science results.

## Definition of done

- all tests pass;
- zero bound-containment violations;
- zero exact-fallback mismatches;
- the Q8FP2 decomposition is validated against source Q8 codes/scales;
- real-Qwen trace coverage is documented;
- all requested \(u\)-statistics and confidence intervals are emitted;
- PCA, residual-SVD, joint-basis, flat-codebook, and tree baselines are compared;
- metadata, residual traffic, compute, timing, memory, and modeled throughput tables are complete;
- one documented command reproduces the pilot experiment;
- no claim is stronger than the measured evidence.
