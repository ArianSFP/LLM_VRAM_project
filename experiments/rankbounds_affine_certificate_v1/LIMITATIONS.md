# Limitations

1. Current positive mathematical evidence stops at Grade B2. The continuous
   float64 RMSNorm plus dequantized-Q8 unembedding surrogate is not the
   authoritative llama.cpp suffix.
2. The source backend blocker remains: a universal interval contract has not
   yet enclosed routed F32 aggregation, residual additions, RMSNorm reduction
   and reciprocal-square-root rounding, dynamic Q8 activation quantization,
   Q8 output-dot accumulation, and complete-vocabulary comparison.
3. Exact signed tail values, per-token component orders, and exact block
   scalar products are oracle diagnostics unless a runtime representation
   supplies them at the counted cost.
4. Per-expert SVD factors may cost more storage than direct residual repair.
   No economy claim is valid without full factors, scales, alignment,
   selectors, and fallback traffic.
5. The corpus has 16 independent sequences. Sequence-clustered intervals are
   screening-level even with 2,000 deterministic bootstrap resamples.
6. The test split must remain unopened by follow-up method selection. Existing
   source reports contain prior test facts for baseline attestation, but new
   methods cannot inspect test tensors before a frozen validation choice.
7. Missing stage rows use `not_measured`; they must not be interpreted as zero
   clearance, zero cost, or zero failure.
8. A certified token decision would not certify hidden, recurrent, KV, or
   authoritative state. CPU/NVMe state restoration remains a separate systems
   requirement.
9. Per-expert two-sided SVD was intentionally not evaluated because the
   predeclared learned-basis expansion rule failed. This is an unavailable
   result, not evidence of a zero SVD clearance rate.
10. The affine-versus-coordinate-versus-global-L2 comparison covers the
    available linear geometry screens; a complete three-mode nonlinear
    affine-RMSNorm propagation was not implemented.
11. Method selection failed on validation, so new-method test tensors remained
    closed. No validation-to-test difference or held-out method interval is
    available.
12. The 16-expert repair benchmark used non-authoritative Python float64 with
    an uncontrolled mixed page cache. Physical NVMe bytes, cache-cold timing,
    authoritative Q8 backend timing, and production throughput are unmeasured.
