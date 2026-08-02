# Next Grade-C Plan

Grade-C work is not yet justified.

First obtain a zero-failure Grade-B2 validation result that soundly covers all
248,320 rows and materially reduces proof traffic before exact dual fallback.
Keep the new-method test split closed unless every validation gate passes and
an operating point is hashed and frozen.

If that prerequisite is achieved, pin the exact llama.cpp backend revision
and operation order, then:

1. Enclose F32 routed aggregation, residual additions, RMSNorm multiply and
   division.
2. For each 32-value activation block, enumerate all possible amax choices,
   FP16 scale values, int8 codes, threshold ties, saturation, subnormals, and
   FTZ/DAZ behavior.
3. Exactify only ambiguous blocks and use checksummed candidate/competitor Q8
   dot tables for stable blocks.
4. Cover the complete vocabulary with integer-dot tree bounds and enforce the
   lowest-token-ID tie rule.
5. Require zero containment failures before any Grade-C claim.

Until then, retain authoritative CPU exact repair as the unconditional
fallback.
