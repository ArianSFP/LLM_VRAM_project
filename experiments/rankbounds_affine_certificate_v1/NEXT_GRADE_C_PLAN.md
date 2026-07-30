# Next Grade-C plan

Grade-C work should begin only if frozen held-out Grade-B2 geometry clears a
material fraction of top-two inequalities by right/output rank at most 32,
has zero containment failures, and remains cheaper than exact final-down
repair after all metadata and fallback traffic.

If that gate passes, implement in this order:

1. Pin the authoritative backend build, compiler flags, CPU feature path,
   tensor dtypes, accumulation order, and strict lowest-token-ID tie rule.
2. Bound the eight-expert routed F32 accumulation and residual addition,
   including each cast and summation-order rounding error.
3. Enclose final RMSNorm over the uncertain hidden set. Prove denominator
   positivity and bound the actual reduction, epsilon addition, reciprocal
   square root, gamma multiply, and casts.
4. Enclose uncertain-state dynamic Q8 activation quantization, including scale
   selection, ties, saturation, and block-local quantization error.
5. Bound authoritative Q8 output dots and accumulation for tight competitors.
6. Cover the complete vocabulary with tight top-K pairwise bounds plus a sound
   coarse tail; expand K whenever the tail can win.
7. Re-run callback-enabled/disabled equivalence and backend discrepancy tests
   without substituting an empirical envelope for an analytic proof.
8. Require exact containment for every genuine row, zero false certificates,
   and full reproduction keys for any failure.
9. Only after soundness, measure CPU/NVMe relay concurrency and distinguish
   work avoided from latency merely hidden.

Grade-B2 geometry failed the gate. Therefore the immediate next engineering
step is a CPU exact scalar/final-down repair relay, not Grade-C arithmetic or a
large affine codebook.

The relay study should:

1. pin a cache-cold and cache-warm protocol separately;
2. measure authoritative Q8 exact scalar and full final-down repairs, not only
   Python float64 residual reconstruction;
3. record logical and physical NVMe reads, page faults, CPU time, and
   wall-clock time;
4. compare one/two competitors and full-output repair;
5. overlap verification with shadow drafting without claiming hidden CPU work
   was avoided;
6. restore the authoritative state checkpoint before continuing.

The current 16-case validation microbenchmark is only a sizing observation:
49.61 ms/expert mean and 396.9 ms modeled for eight experts under an
uncontrolled mixed page cache. More independent activation sequences are the
secondary next step, especially if relay measurements reveal a narrow
cost window where compressed directional repair could matter.
