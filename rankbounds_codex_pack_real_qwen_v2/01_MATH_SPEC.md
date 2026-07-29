# Mathematical Specification

## 1. Linear projection

For one genuine Q8 expert projection:

\[
W_8\in\mathbb R^{m_{\mathrm{out}}\times n_{\mathrm{in}}},
\quad
x\in\mathbb R^{n_{\mathrm{in}}},
\quad
y_8=W_8x.
\]

Definitions:

- \(W_8\): authoritative dequantized matrix induced by source Q8 codes/scales;
- \(W_0\): resident Q8FP2 base under a specified codec;
- \(R=W_8-W_0\): exact residual under the same contract;
- \(x\): exact projection input activation;
- \(y_0=W_0x\): base output;
- \(r_i^\top\): row \(i\) of \(R\);
- \(p_k\): one orthonormal basis direction;
- \(U_v\): basis band at tree node \(v\);
- \(P_v\): cumulative basis along the root-to-\(v\) path;
- \(r_v\): cumulative rank.

## 2. Exact base/residual reconstruction

For every Q8 block and every code position, the converter must verify:

\[
W_8=W_0+R.
\]

Report both code-level and dequantized reconstruction checks. Any mismatch blocks scientific evaluation.

## 3. Path geometry

\[
P_v=[U_{v_0}\;U_{v_1}\;\cdots\;U_v],
\qquad
P_v^\top P_v=I.
\]

Siblings need not be mutually orthogonal because only one sibling occurs on a selected path.

Define:

\[
\Pi_v=P_vP_v^\top,
\]

\[
x_{\perp,v}=(I-\Pi_v)x,
\]

\[
R_{\perp,v}=R(I-\Pi_v).
\]

## 4. Signed rank correction

For node band \(U_v\), precompute:

\[
A_v=RU_v.
\]

At runtime:

\[
\beta_v=U_v^\top x.
\]

With quantized coefficient metadata \(\widehat A_v\), the cumulative correction centre is:

\[
\mu_v=
\sum_{u\in\mathcal P(v)}\widehat A_u\beta_u.
\]

For row \(i\):

\[
\mu_{i,v}=
\sum_{u\in\mathcal P(v)}
\widehat a_{i,u}^\top\beta_u.
\]

## 5. Coefficient error

Store a sound nonnegative elementwise error bound:

\[
H_u\ge |A_u-\widehat A_u|.
\]

Let \(\eta_{i,u}\) be row \(i\) of \(H_u\). Then:

\[
\left|
(a_{i,u}-\widehat a_{i,u})^\top\beta_u
\right|
\le
\eta_{i,u}^\top|\beta_u|.
\]

## 6. Perpendicular-tail radius

Precompute an outward-conservative row radius:

\[
\rho_{i,v}\ge
\|r_i^\top(I-\Pi_v)\|_2.
\]

Then:

\[
|r_i^\top(I-\Pi_v)x|
\le
\rho_{i,v}\|x_{\perp,v}\|_2.
\]

For an orthonormal cumulative basis:

\[
\|x_{\perp,v}\|_2^2
=
\|x\|_2^2-\|P_v^\top x\|_2^2.
\]

## 7. Complete interval and error decomposition

Let \(\epsilon^{\mathrm{arith}}_{i,v}\) enclose basis-storage, projection, reduction, and backend-contract differences.

Define:

\[
e^{\mathrm{coeff}}_{i,v}
=
\sum_{u\in\mathcal P(v)}
\eta_{i,u}^\top|\beta_u|,
\]

\[
e^{\mathrm{tail}}_{i,v}
=
\rho_{i,v}\|x_{\perp,v}\|_2,
\]

\[
e_{i,v}
=
e^{\mathrm{coeff}}_{i,v}
+
e^{\mathrm{tail}}_{i,v}
+
\epsilon^{\mathrm{arith}}_{i,v}.
\]

Then:

\[
(W_8x)_i\in
\mathcal I_{i,v}
=
[y_{0,i}+\mu_{i,v}-e_{i,v},
\;y_{0,i}+\mu_{i,v}+e_{i,v}].
\]

All interval arithmetic must be conservative.

## 8. Rounding-cell sealing

Let \(\operatorname{RN}_\tau\) be target rounding and \(\mathcal C_\tau(z)\) the exact rounding cell of representable value \(z\).

Coordinate \(i\) is sealed iff one unique \(z_i\) satisfies:

\[
\mathcal I_{i,v}\subseteq\mathcal C_\tau(z_i).
\]

Record the signed sealing clearance:

\[
\kappa_{i,v}
=
\operatorname{distance}
(\text{interval centre},\text{nearest rounding boundary})
-e_{i,v}.
\]

- \(\kappa>0\): sealed;
- \(\kappa=0\): tie/boundary case requiring exact endpoint semantics;
- \(\kappa<0\): unresolved.

Also report radius in local ULPs.

## 9. Exact residual-row fallback

For unresolved row \(i\), load exact residual row \(r_i^\top\) and compute:

\[
\delta_i^{\mathrm{exact}}=r_i^\top x.
\]

Then:

\[
y_i^{\mathrm{exact}}
=
\operatorname{RN}_\tau
(y_{0,i}+\delta_i^{\mathrm{exact}}).
\]

Do not double-count rank correction on fallback rows.

## 10. Gate, up, and down

For exact expert input \(x\):

\[
g=W_gx,
\qquad
u=W_ux.
\]

Seal or exactify both, then calculate authoritative prototype SwiGLU:

\[
s=\operatorname{SiLU}(g)\odot u.
\]

For expert \(e\):

\[
d_e=W_{d,e}s_e.
\]

With exact routing weights \(\pi_e\):

\[
\bar d_{\mathrm{route}}=
\sum_e\pi_e\bar d_e,
\]

\[
e_{\mathrm{route},i}
=
\sum_e|\pi_e|e_{e,i}
+
e_{\mathrm{sum},i}.
\]

Report individual and aggregate down sealing.

## 11. Required mathematical tests

1. Path orthonormality.
2. Exact base/residual reconstruction.
3. Decomposition identity.
4. Cauchy–Schwarz containment.
5. Metadata-quantization containment.
6. Tail radii non-increasing down a path in exact arithmetic.
7. Full rank plus exact coefficients gives zero ideal tail.
8. No sealed result differs from reference rounding.
9. Exact-row fallback always matches reference.
10. Routed aggregate interval contains the exact aggregate.
