# VJP contract

For each candidate/competitor margin, reverse mode follows the exact operation
graph authenticated by the smoke trace.  It must expose adjoints at layer-39
MoE output/input, layer-38 output/MoE output/MoE input, and the expert-local
gate, up, down, and routed-aggregate boundaries.

Competitors are processed in bounded batches.  The complete model is not
loaded into a general-purpose autodiff framework.  Recurrent and cache state
edges remain explicit; an unassociated callback node is not silently treated
as a constant.

Validation has five independent parts: deterministic small graphs, central
finite differences, random directional derivatives, sampled genuine captured
activations, and direct final-layer identities.  Reports include the step
sweep, absolute and relative errors, directional error, and the worst
operation.  Nominal VJPs remain Grade B/B1 until a bound valid throughout the
uncertainty region has been derived and tested.

Failures are fail-closed.  Missing adjoints, unsupported operations, non-finite
values, finite-difference instability, or an unexplained discrepancy prevent
Gate A and all downstream claims that depend on the affected VJP.

## Grade-B1 oracle binding

Every persisted layer-38/layer-39 controlled oracle record carries aggregate
`layer{l}_q_moe_aggregate` and per-slot
`layer{l}_q_selected_down_output`. The record, manifest, and VJP artifact bind
`dm_d_routed_aggregate_before_selected_expert_route_weight` and
`q_selected_down_output_equals_route_weight_times_q_moe_aggregate_bit_exact`,
plus the SHA-256 of both arrays. The loader recomputes the per-slot identity
bit-exactly before any contraction, so preweighting an aggregate q or applying
a route weight twice fails closed.

The oracle opens and hashes both its Gate-A replay summary and its VJP audit.
The controlled evidence additionally cross-binds candidate, shadow-candidate,
and authoritative-candidate IDs; base margins; the base-model/codec digest;
model SHA; trace SHA; replay artifact SHA; and every sequence/position q-array
hash. Original NPZ types are checked before promotion: aggregate and per-slot q
and route weights are float64, captured down inputs are float32, routes and
competitors are int32, and base margins are float64.

The present `genuine_suffix_vjp.py` harness/audit schemas are pre-Gate-A and do
not construct this controlled evidence schema. Retagging or self-attesting
those documents cannot authorize genuine evaluation: the genuine path is
unconditionally blocked before evidence and traffic until a dedicated builder
and authenticated factory/proof-token verifier exist.
