# Mathematical contract

## Target

The target is a fail-closed certificate for the greedy token of the continuous,
dequantized-Q8 model.  Layer indices are zero based.  The initial uncertain
operators are the selected routed-expert down projections in layers 38 and 39.
All other values are exact at Grade B1 and are propagated under declared
enclosures at Grade B2_FR/B2.

For candidate `d` and competitor `j`, the strict margin is
`m[d,j] = z[d] - z[j]`.  Certification requires a strictly positive lower
bound for every vocabulary competitor.  Equality is resolved by the backend's
lowest-token-ID tie rule; a non-strict bound never certifies.

## Evidence boundaries

- Grade A compares approximate and authoritative candidate tokens only.
- Grade B uses nominal directional effects or nominal VJPs.
- Grade B1 resets each uncertain operator to authenticated exact activations
  and nominal adjoints.  Signed effects may be summed across layers, but the
  uncertain hidden state is not propagated.
- Grade B2_FR begins from an exact layer-38 checkpoint and propagates every
  declared uncertainty through the observed suffix while conditioning on a
  fixed route.
- Grade B2 additionally certifies router top-k stability and the full
  248,320-row vocabulary.

No Grade B/B1 object is described as rigorous or deployable.  A missing value,
unsupported operator, invalid interval, non-finite number, route ambiguity, or
failed reconstruction is an ambiguity, never numeric zero.

## K=2 down-only local oracle

For layer `l`, selected expert `e`, route weight `w[l,e]`, exact expert input
`x[l,e]`, residual matrix `R[l,e]`, and exact nominal downstream margin
adjoint `q[l,d,j]`, the `q` boundary is defined exactly as

`q[l,d,j] = d m[d,j] / d routed_aggregate[l]`.

The persisted evidence carries both that aggregate adjoint and the adjoint at
each selected down-output slot:

`q_selected[l,e,d,j] = w[l,e] q[l,d,j]`.

The equality is recomputed in binary64 and must match bit-exactly. The
controlled evaluator contracts the per-slot `q_selected` directly, which is
equivalent to applying `w[l,e]` exactly once:

`D[l,e,d,j] = R[l,e]^T q[l,d,j]`

`delta_m[l,e,d,j] = w[l,e] D[l,e,d,j]^T x[l,e]`.

The `x[l,e]` payload must be the captured, materialized selected routed-SwiGLU
down input. Recomputing it from a captured MoE input does not satisfy the exact
activation-reset contract.

The K=2 Grade-B1 centre is the signed sum over both layers and selected
experts. D4, D6, and exact-directional rows are nested and audited for
containment. `base_only_unavailable` has no transmitted sound enclosure in
this oracle and is explicitly unavailable/unbounded for clearance. Exact local scalar
magnitudes may be reported as oracle diagnostics but never become free
base-only radii.

`base_margin + sum(delta_m)` is a nominal Grade-B1 oracle margin. It is not an
authoritative nonlinear target-model margin, a rigorous bound, or a token
certificate. Therefore top-K decisions are named nominal oracle clearances
and false-certificate accounting is not applicable.

## Current implementation boundary

`src/k2_down_oracle.py` is controlled-fixture-ready only. Its deterministic
fixture codec uses a float32 authoritative projection, an all-positive-zero
base, and the same-dtype residual `authoritative - base`; the loader rederives
and byte-compares both files. Base margins and both q families are bound by the
same codec/model-evidence digest. Genuine evaluation is stopped before record,
projection, or traffic access until an authenticated genuine input builder and
non-caller-forgeable factory/proof token exist. No scientific writer is enabled.

## Arithmetic

Sound enclosures use finite binary64 endpoints with outward rounding.
Transcendental bounds state their implementation and precision.  Empirical
backend-replay errors are reported separately from real-arithmetic bounds; an
observed maximum is never promoted to a universal bound.
