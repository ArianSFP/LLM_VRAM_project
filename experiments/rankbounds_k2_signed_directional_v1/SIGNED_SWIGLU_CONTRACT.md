# Signed directional SwiGLU contract

For one coordinate, `f(g,u) = SiLU(g) u`.  Residuals are decomposed into a
signed centre plus an independent certified remainder:

`g = gc + epsilon_g`, `u = uc + epsilon_u`, with
`|epsilon_g| <= r_g`, `|epsilon_u| <= r_u`.

The centre is evaluated nonlinearly: `xc = SiLU(gc) * uc`.  The first-order
terms are `uc SiLU'(gc) epsilon_g` and `SiLU(gc) epsilon_u`.

For the segment `g in [gc-r_g,gc+r_g]` and
`u in [uc-r_u,uc+r_u]`, multivariate Taylor's theorem gives the safe
second-order coordinate radius

`0.5 sup|u SiLU''(g)| r_g^2 + sup|SiLU'(g)| r_g r_u`.

There is no `u,u` term.  The mixed Hessian contributes twice inside the
quadratic form and therefore has coefficient one after the outer factor
one-half.  Supremums are interval enclosures over the full rectangle, not
point samples.  This Taylor enclosure is intersected only with independently
valid exact-coordinate and affine enclosures.

For the directional down row `a = ac + epsilon_a` and
`x = xc + epsilon_x`, the scalar expansion retains all four terms.  A safe
coordinate radius is

`|ac|^T r_x + r_a^T |xc| + r_a^T r_x`.

Block-L2 variants apply Cauchy-Schwarz separately per block, including the
cross product `||r_a||_2 ||r_x||_2`.  Shared affine symbols are retained only
when their common origin is authenticated.  Independent tails never share a
symbol for the purpose of cancellation.

