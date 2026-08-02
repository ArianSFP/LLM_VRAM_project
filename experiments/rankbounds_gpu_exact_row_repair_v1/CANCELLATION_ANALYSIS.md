# Cancellation analysis

Status: complete for the authenticated one-token layers 38 and 39 smoke.

For each output row and input block, the exact offline diagnostic scalar is

```text
delta_e,b = rho_e * dot(R_e,i,b, x_e,b)
```

The four diagnostic magnitudes are

```text
B0 = sum_e abs(rho_e) * sum_b norm2(R_e,i,b) * norm2(x_e,b)
B1 = sum_e sum_b abs(delta_e,b)
B2 = sum_e abs(sum_b delta_e,b)
B3 = abs(sum_e sum_b delta_e,b)
```

When their denominators are nonzero, report `B0/B1` as the within-block Cauchy
gap, `B1/B2` as cross-block cancellation gain, `B2/B3` as cross-expert gain,
and `B0/B3` as total gain. Undefined ratios remain unavailable; they are never
encoded as numeric zero or infinity without an explicit policy.

These exact signed values are Grade-B post-hoc oracles. R0 may use only `B0`.
D4/D6 may shrink a deployment radius only by the signed bands actually loaded
for that row. Exact-block refinement may shrink it only for fetched blocks.
The report must separately quantify cancellation recovered and still hidden at
each stage.

Sealing before and after adding `z` is a rounding-cell shift/clearance effect,
not residual cancellation. It receives its own table and label.

The genuine diagnostics show large cancellation, but none of it creates an
exact float32 seal before the complete residual is known.  Mean gains are:

| Layer | B | within-block B0/B1 | cross-block B1/B2 | cross-expert B2/B3 | total B0/B3 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 38 | 512 | 29.2324 | 1.0000 | 2.7154 | 85.4897 |
| 39 | 512 | 29.3321 | 1.0000 | 2.8515 | 88.0146 |
| 38 | 32 | 6.9935 | 3.8636 | 2.7154 | 79.3415 |
| 39 | 32 | 6.9667 | 3.8486 | 2.8515 | 80.9515 |
| 38 | 1 | 1.0000 | 15.0980 | 2.7154 | 44.1246 |
| 39 | 1 | 1.0000 | 15.5131 | 2.8515 | 46.7621 |

These are Grade-B oracle summaries. D4 and D6 each reduce the unseen code-cell
radius by roughly fourfold, yet `f` remains 1.0 at both layers because float32
rounding-cell clearance is many orders of magnitude smaller than the remaining
tail. Adding the authoritative shared/residual stream changes the rounding
cell but seals zero additional coordinates.

The complete layer-39 exact-block test strengthens this conclusion. At B=32,
all five policies, including the oracle policy, fetched all 128 expert-blocks
per coordinate: 3,072 packed residual bytes and the complete six-bit payload.
Containment failures and continuous false seals were zero. The continuous
sealed word differed from the captured Q8xQ8 backend word for every coordinate,
so these oracle results cannot be promoted to Grade C.

Detailed rows are in `artifacts/tables/cancellation_decomposition.csv` and
`artifacts/tables/exact_block_refinement.csv`.
