# Mathematical contract

## Continuous folded head

For this verified model,

\[
z_j =
\frac{u_j^\mathsf{T}(\gamma\mathbin{\odot}h)}
{\sqrt{\lVert h\rVert_2^2/2048+\epsilon}},
\qquad
g_j=\gamma\mathbin{\odot}u_j .
\]

The GGUF metadata gives
`qwen35moe.attention.layer_norm_rms_epsilon =
9.999999974752427e-07`, which is strictly positive. Therefore the
denominator is finite and strictly positive for every finite hidden state,
and it is common to all 248,320 vocabulary rows. The continuous decision is
therefore

\[
\operatorname*{argmax}_j z_j
=
\operatorname*{argmax}_j g_j^\mathsf{T}h .
\]

This is not an assumption. Model inspection found `output.weight` and
`output_norm.weight` but no `output.bias`, `lm_head.bias`, or equivalent
tensor. Across the 12 authenticated train/validation trace graphs, all 96
`result_output` records are direct `MUL_MAT(output.weight, result_norm)`
operations and none has a bias/add source.

The genuine audit reconstructed the declared continuous final hidden state
from source Q8_0 final-down weights and the captured fixed branches. Full
continuous RMSNorm plus the dequantized Q8 output head and the folded
numerator scan selected the same lowest-ID argmax on all 96/96 train and
validation positions. Denominators ranged from
`0.2898508496177494` to `0.5134424467807512`. The largest ordinary
binary64 identity discrepancy was `1.5987211554602254e-14`; this diagnostic
error is not used as a proof radius.

Verdict: **VALID** for the continuous dequantized-Q8 head. The Stage-1
numerical scan is Grade B nominal evidence; it is not itself a Grade-B2
proof-database certificate.

## Exact input values

Source Q8_0 values are interpreted as the exact real product of one binary16
block scale and one signed int8 code. Captured F32 tensors and the F32
`output_norm.weight` values are widened to binary64 without changing their
exact binary-rational values. For folded output rows, every binary64 product
is checked by integer-ratio equality before a zero-radius value is accepted.

The high2-centered split is performed in code units:

\[
W_8=W_0+R
\]

before the binary16 scale is applied. Source reconstruction must be
bit-identical in binary64. Ordinary GEMM/GEMV output is only an interval
centre. Its radius includes an outward absolute-product sum, a conservative
Higham \(\gamma_n\) reduction term, propagated input radii, and an underflow
allowance. A deterministic subset is independently checked with an integer
dyadic superaccumulator and `Decimal`.

## Signed dual identity

For the ordered selected experts,

\[
h=h_0+\sum_e w_eR_ex_e,\qquad
T_{e,j}=R_e^\mathsf{T}g_j,
\]

and

\[
D_{e,d,j}=R_e^\mathsf{T}(g_d-g_j)=T_{e,d}-T_{e,j}.
\]

Thus

\[
M_{d,j}=(g_d-g_j)^\mathsf{T}h_0+
\sum_e w_eD_{e,d,j}^\mathsf{T}x_e .
\]

Every independent uncertainty is added with an absolute sign; nominal
cancellation never cancels proof radii. A pair clears only when its outward
lower endpoint is strictly greater than zero.

## Route-query identity

For the captured expert order \(e_1,\ldots,e_8\), define

\[
q=[h_0,w_1x_1,\ldots,w_8x_8],\qquad
F_j=[g_j,T_{e_1,j},\ldots,T_{e_8,j}].
\]

Then \(F_j^\mathsf{T}q=g_j^\mathsf{T}h\). Expert blocks are never silently
sorted: expert IDs, their order, routing weights, normalization contract,
trace hash, and model hash are committed by the route signature.

The genuine route-query audit checked this identity for the label-free
shadow candidate on all 96 train/validation tokens, using 768 authenticated
stored `T`-row reads. There were zero route-order, direct-overlap, blockwise
overlap, or containment failures. The maximum binary64 centre difference was
`5.329070518200751e-15`, and the maximum difference divided by the combined
outward radius was `5.431747043426846e-05`. This is a contained identity
audit, not a vocabulary certificate.

## Progressive intervals and exact fallback

Each progressive coefficient stage is an outward enclosure on a nested
power-of-two grid. A refinement stores a signed centre correction and a
smaller residual interval; it cannot widen any earlier coefficient
interval. Blockwise dot radii use

\[
\sum_e |w_e|\sum_b \rho_{e,b}\lVert x_{e,b}\rVert_2
\text{outward arithmetic terms}.
\]

The final stored binary64 lower/upper endpoints contain the reference dual
row. Directed endpoint-dot or exact dyadic accumulation is used for the
interval-complete fallback. A nominal float64 GEMM result is never promoted
to exact evidence.

## Full-vocabulary node bound

For every member \(j\) of a vocabulary node \(G\), stored metadata proves

\[
\lVert F_{j,b}-c_{G,b}\rVert_2\le r_{G,b}.
\]

Consequently

\[
U_G(q)=c_G^\mathsf{T}q+\sum_b r_{G,b}\lVert q_b\rVert_2
+\text{contained expert-tail terms}
+\text{arithmetic terms}
\]

is an upper bound for every member. A node is removed only when the
candidate lower bound is strictly greater than \(U_G\); overlap and ties
survive. The validation pilot accounted for every one of the 248,319
competitors per token, but its conservative expert tail eliminated none.
Therefore it made no Grade-B2 claim.

## Tie rule and evidence boundary

Vocabulary scans use ascending token IDs and strict greater-than updates, so
an exact tie selects the lowest token ID. The folding result says nothing
about the pinned dynamic-Q8 output activation. F32 operation order, amax
selection, FP16 scale rounding, reciprocal and int8 rounding, saturation,
SIMD behavior, and Q8 dot accumulation remain outside this continuous
contract. No Grade-C claim follows from denominator cancellation.
