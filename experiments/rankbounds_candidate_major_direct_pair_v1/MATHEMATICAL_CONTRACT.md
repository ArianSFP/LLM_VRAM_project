# Mathematical contract

## Continuous target

Let `G` be the folded output matrix with row `g_j^T`, `h0` the exact rank-zero shadow state, `R_e` the selected expert residual down matrix, `x_e` its exact captured down input, and `w_e` its exact routing weight. For runtime shadow candidate `d` and competitor `j`, the continuous dequantized-Q8 margin is

```text
M(d,j) = (g_d - g_j)^T h0
       + sum_e w_e (T_e[d] - T_e[j])^T x_e,

T_e = G R_e.
```

The certificate target is strict positivity for every `j != d` across vocabulary IDs `0..248319`. Equality remains unresolved. Candidate exclusion occurs only after lowest-token-ID tie semantics have been preserved.

## Candidate-major direct-pair rows

For candidate `d`, expert `e`, and competitor `j`, define

```text
v_e,d,j = T_e[d] - T_e[j].
```

`T_e` is never materialized for all experts at once. A vocabulary chunk of `G` is multiplied by one expert residual, with a binary64 signed centre and an outward rounding radius. Subtracting the candidate seed from each chunk produces an interval-complete direct-pair row. All deployed norms are derived from the outward absolute upper endpoint of this explicit interval.

## Safe residual bounds

For coordinate blocks `B_b`, each selected expert satisfies

```text
|v_e,d,j^T x_e|
    <= sum_b ||v_e,d,j,B_b||_2 ||x_e,B_b||_2.
```

The route radius is

```text
B(d,j) = sum_e |w_e|
               sum_b upper(||v_e,d,j,B_b||_2)
                     upper(||x_e,B_b||_2).
```

Block width 512 is direct-pair L2. Block width one is the sound absolute-product bound `sum_i upper(|v_i|) upper(|x_i|)`; it is not the exact signed dot. Every multiplication, sum, norm, cast, interval subtraction, and radius decode is rounded outward.

Any individually valid Hölder, blockwise, compact-decoding, or later direct-D tail radius may be intersected by taking the minimum radius only after its independent containment audit passes.

## Complete scan

For each vocabulary row, the scan forms a lower margin endpoint from the exact base-margin interval plus the chosen candidate-major route radius. It processes all vocabulary IDs exactly once, excludes the candidate only with tie semantics intact, and retains every competitor whose strict lower margin is not positive.

A Grade-B2 certificate is issued only when the surviving set is empty and the candidate is correct under the continuous target. Candidate correctness is reported separately because shadow agreement is Grade A evidence, not a proof.

## Survivor refinement

Only rows for full-vocabulary survivors may enter the direct-D cascade:

```text
D4 -> D4 plus sparse signed corrections -> D6 -> interval-complete exact D.
```

Each stage carries a certified remaining tail. Stages are nested, survivor sets may only shrink, and exact-D is the final permitted mathematical fallback. No higher-precision expert-weight fetch is a normal refinement stage. An equality or interval crossing zero after exact-D remains uncertified.

## Fail-closed conditions

The affected method is blocked by any interval miss, decoded-radius underestimate, incomplete vocabulary coverage, duplicate or missing token row, negative-width interval intersection, premature pruning, wrong tie result, table-hash mismatch, forbidden target/oracle input at a deployable entry point, or concrete test evidence while test access is closed.

