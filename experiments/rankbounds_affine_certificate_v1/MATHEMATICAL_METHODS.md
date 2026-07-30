# Mathematical methods

## Signed gap decomposition

For one selected final-layer expert, residual matrix \(R_e\), effective down
input \(x_e\), downstream margin direction \(a_e\), cumulative orthonormal
right basis \(P_r\), and \(Q_r=I-P_rP_r^T\), the omitted signed scalar is

\[
\delta_e = a_e^T R_e Q_r x_e
          = (Q_r R_e^T a_e)^T(Q_r x_e).
\]

The current per-expert Cauchy radius is

\[
b_e=\lVert Q_rR_e^Ta_e\rVert_2\lVert Q_rx_e\rVert_2.
\]

For the eight routed experts the diagnostic hierarchy is

\[
B_{\rm cs}=\sum_e b_e,\quad
A_{\rm expert}=\sum_e|\delta_e|,\quad
S_{\rm signed}=\left|\sum_e\delta_e\right|.
\]

The ratios

\[
G_{\rm cs}=B_{\rm cs}/A_{\rm expert},\quad
G_{\rm cancel}=A_{\rm expert}/S_{\rm signed},\quad
G_{\rm total}=B_{\rm cs}/S_{\rm signed}
\]

are undefined when their denominator is zero. The raw tables retain nulls and
zero-denominator flags; no arbitrary epsilon is inserted. Where all are
defined, `G_cs * G_cancel == G_total` is audited within floating-point
tolerance.

The continuous suffix residual separates first-order local error from RMSNorm
curvature. A second residual separates the continuous real-unembedding
surrogate from captured authoritative logits. These diagnostics are reported
both signed and absolute so a small ratio caused by a near-zero denominator is
not mistaken for a small error.

## Nested diagnostic oracles

- Oracle 0: the summed global Cauchy radii.
- Oracle 1: sum of exact absolute expert scalars.
- Oracle 2: exact signed aggregation across experts.
- Oracle 3: exact continuous RMSNorm plus real-valued unembedding.
- Oracle 4: captured authoritative target margin.

Oracles 1–4 reveal attainable geometry but depend on exact values unavailable
to a deployment certificate. They are not labelled deployable.

## Token-directed right bases

All learned directions use training sequences only:

- activation PCA of normalized \(x_e\);
- shared residual SVD from streamed \(\sum_eR_e^TR_e\);
- dual PCA of raw or normalized \(R_e^Ta_e\);
- trace-normalized primal/dual covariance mixtures;
- a deterministic certificate-greedy dictionary scored by robust deficit
  reduction per encoded byte and compute cost;
- a seeded random orthonormal control.

Directions beyond the numerical support of genuine training samples are
`unsupported_completion_direction`, not learned evidence. Validation may
select method, rank, covariance weight, and coefficient precision. Test data
cannot influence these choices.

## Blockwise bounds and signed repair

For an orthogonal coordinate partition \(\{B_b\}\),

\[
B_{\rm block}=\sum_b
\lVert(QR^Ta)_{B_b}\rVert_2\lVert(Qx)_{B_b}\rVert_2.
\]

This cannot exceed the corresponding global Cauchy product apart from stated
outward-rounding tolerance. Width one reduces to
\(\sum_i|v_ix_i|\). Exactified blocks move their signed dot products into the
centre while unevaluated blocks retain independent absolute radii. Unknown
tails from different experts never share a symbol merely to create
cancellation.

## Two-sided SVD

For \(R=U\Sigma V^T\), explicit components contribute signed centres
\(\sigma_t(u_t^Ta)(v_t^Tx)\). The remaining exact thin-SVD tail is bounded by

\[
\sigma_{g+1}\lVert U_{\rm tail}^Ta\rVert_2
                 \lVert V_{\rm tail}^Tx\rVert_2.
\]

Singular-block bounds use each block's largest singular value. Ordinary power
iteration is rejected as a sound upper bound because it generally approaches
the spectral norm from below.

## Shared affine core

For orthonormal input basis \(P\), output basis \(G\), and expert core
\(C_e=G^TR_eP\), let \(\alpha=P^Tx\), \(\beta=G^Ta\). The signed core centre is
\(\beta^TC_e\alpha\). With \(x_\perp=Q_Px\) and \(a_\perp=Q_Ga\), all three
cross terms remain in the radius:

\[
\begin{aligned}
B_{\rm cross}\le&
\lVert\beta\rVert\lVert G^TRQ_P\rVert\lVert x_\perp\rVert\\
&+\lVert a_\perp\rVert\lVert Q_GRP\rVert\lVert\alpha\rVert\\
&+\lVert a_\perp\rVert\lVert Q_GRQ_P\rVert\lVert x_\perp\rVert .
\end{aligned}
\]

Every operator norm is exact, a certified eigensolver upper bound, or a
Frobenius upper bound. Quantized \(P,G,C\) terms are added analytically rather
than assessed only by reconstruction error.

## Affine generators

Uncertainty is represented as

\[
\Delta h=c+A\xi+e,\qquad \xi_i\in[-1,1],\quad\lVert e\rVert_2\le\rho .
\]

For a margin direction \(a\),

\[
|a^TA\xi|\le\lVert A^Ta\rVert_1,\qquad
|a^Te|\le\rho\lVert a\rVert_2.
\]

Shared affine variables are permitted only when a real shared latent
coefficient and its range are documented. Independent residual tails remain
independent. Nominal VJP propagation through RMSNorm is Grade B/B2, not a
nonlinear-region proof.

## Outward arithmetic and audit

Quantities named bounds use conservative rounding or an explicitly safe norm.
Each genuine row is checked for containment, finiteness, basis orthogonality,
trace/model hashes, and route/expert identity. One containment failure blocks
the affected method.

## Realized validation screens

All method learning used eight training sequences/64 positions; selection used
four validation sequences/32 positions. The exact-coefficient right-basis
screen compared 12 methods at ranks 0–64. Its predeclared expansion rule
required a rank≤32 token-clear improvement over rank zero or a 2× median-bound
reduction. No method passed.

Blockwise Cauchy was then evaluated as an offline geometry oracle across six
coordinate systems and widths 1–512. Signed width-16 refinement exactified
blocks progressively while retaining the other blocks as independent radii.
The per-expert two-sided SVD subset was skipped by the failed expansion rule.

The shared core used activation PCA for \(P\), normalized train margin
sensitivity PCA for \(G\), exact float64 cores for geometry, and safe
Frobenius operator-norm upper bounds. The tested grid was
\((r_x,r_a)\in\{(4,4),(8,8),(16,16),(32,32),(8,16),(16,8)\}\).
Float32 appears only in the declared packed economic model; it was not promoted
to a validation certificate because exact geometry already failed.

Confidence intervals use 2,000 deterministic bootstrap replicates clustered
by whole sequence (seed 20260730), with equal sequence weight. With four
validation sequences they are screening-level.
