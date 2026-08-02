# GPU exact-row repair for Qwen3.6-35B-A3B Q8_0 DOWN projections

This isolated experiment tests sound low-bit interval sealing followed by signed
D4/D6 refinement and authoritative sparse-Q8 row fallback.  Scientific claims
are gated by an a-priori replay contract and carry explicit evidence grades.

All generated files, caches, build products, and run outputs live under this
directory.  The authoritative GGUF and four declared source experiments are
opened read-only.

Current source freeze: `agent/rankbounds-k2-signed-directional-v1` at
`fcf0b706247e6b8937b57bd8d117ddf7c4916a54`.

Current outcome: Gate A and cache alignment pass. The authenticated L38/L39
smoke has zero containment failures and exact mixed continuous vectors after
fallback, but every coordinate remains ambiguous through D6. Best logical
traffic is 1.009117 times the complete six-bit residual, so the local method is
ineffective. All-layer, K=2 continuity, and deployable GPU Grade C remain
blocked and are not inferred from the smoke result. A supplemental A100
PyTorch CUDA pilot reproduced the dense-survivor geometry without CPU expert
matrix arithmetic, but its non-directed continuous Q8 path did not reproduce
the pinned backend words and is Grade A only. Final after-hashes pass for all
declared source/scientific inputs; the broader repository audit fails closed on
concurrent tracked changes in a sibling experiment.
