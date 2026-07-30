# Mathematical contract

## Authoritative target

The target is the greedy token produced by the pinned CPU-only
`llama-ranktrace`/llama.cpp backend from the unmodified
`Qwen3.6-35B-A3B-Q8_0.gguf`. The file is opened read-only with file-backed
`mmap`; Q8_0 weights, operation order, binary dtypes, and the backend's
lowest-token-ID tie rule are part of the target. A dequantised NumPy matvec is
only a reference calculation and never silently replaces this target.

## Strict token decision

For shadow logits \(\hat z\), the candidate is

\[
d = \operatorname*{argmax}_{j}^{\mathrm{lowest\ ID}}\hat z_j.
\]

For every \(j\ne d\),

\[
\hat m_j=\hat z_d-\hat z_j,\qquad
M_j=z_d-z_j.
\]

An evidence-grade-C certificate requires an outward-rounded analytical value
\(B_j\) satisfying

\[
|M_j-\hat m_j|\le B_j
\]

over the complete stated uncertainty set. Its slack is

\[
\min_{j\ne d}(\hat m_j-B_j).
\]

The token certifies if and only if this slack is strictly greater than zero.
Equality is ambiguous. A certified candidate that differs from the
authoritative target is a blocking false certificate.

## Rank decomposition

For a projection, source Q8_0 codes and scales define the real matrix \(W_8\).
The selected exact Q8FP2 codec defines \(W_0\), and

\[
R=W_8-W_0.
\]

The codec implementation must reconstruct each source-derived value under the
documented real-arithmetic contract. For a cumulative orthonormal basis \(P_r\)
and \(Q_r=I-P_rP_r^\mathsf T\), the omitted residual is

\[
e_r=RQ_rx.
\]

For a margin sensitivity \(a\),

\[
|a^\mathsf T e_r|
\le
\|Q_rR^\mathsf Ta\|_2\,\|Q_rx\|_2.
\]

Finite orthogonality defects, stored-basis error, coefficient quantisation,
coefficient arithmetic, and projection arithmetic are added as separate
non-negative outward-rounded terms. An empirical error distribution is never
used to reduce one of these terms.

In this implementation, coefficient mode `16` is signed int16 with one
float32 scale per output row (`int16_row_scaled`), not IEEE float16. Modes 8
and 4 use the analogous row-scaled integer codecs. True IEEE-float16
coefficients were not implemented or evaluated in this run.

## Routed final-down uncertainty

At Level 3 the final-MoE input, route, weights, gate/up results, and
materialised down inputs are exact captured target values. Only the eight
selected routed down projections are approximated. If expert \(e\) has an L2
output radius \(E_e\), the routed aggregate radius is

\[
E_{\mathrm{routed}}
\le
\sum_e |w_e|E_e,
\]

with outward rounding. Captured shared-expert and residual branches are held
fixed. Their use does not certify any earlier state.

The implementation also supports coordinate boxes. Weighted interval sums
take all sign cases and round each lower endpoint downward and each upper
endpoint upward.

## Final RMSNorm

The implemented normalization is checked against the actual graph:

\[
f(h)=\gamma\odot h/
\sqrt{\|h\|_2^2/d+\epsilon}.
\]

For a centre \(\hat h\) and \(\|h-\hat h\|_2\le E_h\), every point on the
segment between \(h\) and \(\hat h\) has denominator at least

\[
s_{\min}=
\sqrt{\max(\|\hat h\|_2-E_h,0)^2/d+\epsilon}.
\]

For \(g(h)=h/\sqrt{\|h\|_2^2/d+\epsilon}\), the Jacobian has tangential
eigenvalue \(1/s\) and radial eigenvalue \(\epsilon/s^3\), whose magnitudes are
both at most \(1/s\). Therefore

\[
\|f(h)-f(\hat h)\|_2
\le
\frac{\|\gamma\|_\infty}{s_{\min}}E_h.
\]

The code evaluates every norm, subtraction, division, and square root
outward. A separate coordinate implementation bounds every square (including
intervals crossing zero), the positive denominator, interval division, and
the signed scale \(\gamma_i\).

## Unembedding and whole vocabulary

For normalized-hidden L2 radius \(E\) and unembedding rows \(u_j\),

\[
B_j\le\|u_d-u_j\|_2 E
\]

before coefficient and backend arithmetic terms are added. Tight pairwise
bounds are used for the selected shadow competitors. Every token outside that
set is covered by

\[
\hat z_d-\|u_d\|_2E
>
\hat z_j+\|u_j\|_2E.
\]

The tight set expands automatically while this coarse tail test is
inconclusive. A token can certify only after all 248,320 vocabulary rows are
either tightly bounded or soundly eliminated.

For coordinate hidden intervals, an unembedding row interval is computed by
signed interval multiplication and outward summation; this is a second,
independent sound approach.

## Nonlinear and router intervals

SiLU intervals evaluate both endpoints and every internal stationary point in
the interval, including the non-monotone negative region. Product intervals
take all four endpoint products. Point-valued down coefficients are forbidden
when the down input is uncertain.

For an uncertain router input and a shadow top-8 set \(S\), the route certifies
only if

\[
\min_{e\in S}\underline g_e
>
\max_{f\notin S}\overline g_f.
\]

Otherwise rigorous propagation stops at that router or performs an explicitly
recorded exact repair.

## Evidence boundary

- `empirical_shadow_agreement` compares tokens and errors; it is not a
  certificate.
- `nominal_vjp_oracle` evaluates the exact Jacobian of the documented
  continuous float64 RMSNorm plus dequantized-Q8 real-unembedding surrogate
  at one trajectory. The authoritative backend includes F32 ordering and
  discontinuous dynamic-Q8 activation quantization, so this is neither its
  exact Jacobian nor a nonlinear-region certificate.
- `rigorous_suffix_certificate` requires analytical coverage of every
  uncertain operation, including the authoritative backend arithmetic.
- `empirical_capture_backend_certificate` uses an analytical suffix bound plus
  a separately labelled empirical backend envelope. It is not universal.
- `production_backend_validated` is reserved for post-upgrade kernels.

If the backend rounding mode, subnormal policy, kernel selection, or operation
order needed by an analytical arithmetic envelope is not established, the
result is not promoted to Grade C.

For the executed final-down experiment, captured routed-multiply,
slot-aggregation, shared-add, and residual-add ordering has a zero-mismatch
Grade-D audit but no analytical Grade-C contract. Assuming those preceding
operations were enclosed, the first known unsupported final-head operation is
the pinned F32 RMSNorm square/reduction, followed by dynamic Q8 activation
quantization and the Q8 output dot. Consequently no genuine whole-token
Grade-C certificate is authorized in this experiment.

## State boundary

A token certificate proves only the greedy token decision. It does not prove
that the shadow residual, recurrent state, KV state, or any later token
context equals the target. The CPU/NVMe verifier remains authoritative and
must complete or exactly repair the accepted prefix before its state is used
as a new checkpoint.
