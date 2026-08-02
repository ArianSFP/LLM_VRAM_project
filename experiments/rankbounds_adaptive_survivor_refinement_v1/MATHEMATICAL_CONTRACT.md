# Mathematical contract

For output row `G_j = gamma .* U_j`, candidate `d`, competitor `j`, selected
expert `e`, residual down matrix `R_e`, routed input `x_e`, and routing weight
`w_e`, define

```
D_e,d,j = R_e^T (G_d - G_j)
M_d,j = (G_d - G_j)^T h0 + sum_e w_e D_e,d,j^T x_e.
```

Every deployed stage maintains an outward interval
`[centre - radius, centre + radius]` containing `M_d,j`. A competitor clears
only when the strict lower endpoint is positive. Equality is unresolved and
the lowest-token-ID tie convention is preserved.

Block refinements intersect valid radii by taking their minimum. Direct-D
stages add signed centres and retain outward tails. Survivor sets must be
monotonically non-increasing, vocabulary IDs `0..248319` must be covered
exactly once before candidate exclusion, and a missed survivor blocks the
method.

Forbidden deployable inputs include `full_hidden`, `correction_hidden`,
`full_hidden - base_hidden`, target tokens, target logits, and exact hidden
residual corrections.

