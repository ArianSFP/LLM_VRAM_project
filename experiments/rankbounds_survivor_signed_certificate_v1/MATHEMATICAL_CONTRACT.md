# Mathematical contract

For expert residual `R_e`, folded head `G`, orthonormal vocabulary factor `H`,
and `C_e = H^T G R_e`, the exact expert-side operator is

`T_e = G R_e = H C_e + E_e`.

At runtime the deployable centre is

`G h0 + H sum_e(w_e C_e x_e)`.

For candidate `d` and competitor `j`, every reported residual radius encloses

`sum_e w_e (E_e[d] - E_e[j])^T x_e`

without evaluating that signed aggregate.  Direct-D refinement instead uses
authenticated intervals for `R_e^T(G_d-G_j)` and progressively loads signed
coefficient information.  A competitor clears only when its outward lower
margin is strictly positive.  Equality is unresolved and the lowest-token-ID
tie rule is retained.

Grade-B2 code accepts only runtime-observable inputs and static proof metadata.
Exact final hidden states and target scores are audit-only.

The genuine coarse screen represents the residual using the exact algebraic
identity `H = G A + F`, `P_e = R_e - A C_e`, hence

`T_e - H C_e = G P_e - F C_e`.

It bounds the `G P_e` term with outward block-operator norms and the `F C_e`
term with an outward relation-row radius. All binary64 dot products, route
products, route sums, and score subtractions carry explicit rounding radii,
including subnormal allowances. The complete scan covers vocabulary IDs
0 through 248319 exactly once, excludes only the shadow candidate, and keeps a
competitor whenever its strict lower margin is non-positive.

This enclosure was contained on all 5,120 sampled genuine audit rows. Its
geometry was nevertheless too loose: every non-candidate row survived every
evaluated operating point. Containment is therefore established only for the
implemented hidden-side screen, not for the unrun full-vocabulary direct-pair
library listed in `PROTOCOL_LIMITATIONS_AUDIT.md`.
