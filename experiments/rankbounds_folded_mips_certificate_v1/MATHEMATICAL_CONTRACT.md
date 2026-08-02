# Mathematical contract

The scope is `final_selected_expert_down_only`. All earlier layers, routing,
top-eight experts, routing weights, gate/up results, down inputs, shared expert,
and other residual branches are exact and fixed.

Let `G[j] = gamma .* U[j]`, `W8_e = W0_e + R_e`, and let `h0` be the rank-zero
shadow state. The continuous score vector is

`s = G h0 + sum_e w_e G R_e x_e`.

For a shared vocabulary basis `H`, every deployed expert operator is defined
by an explicit core and residual:

`G R_e = H C_e + E_e`.

The candidate-versus-competitor centre is

`(G[d]-G[j]) h0 + (H[d]-H[j]) sum_e w_e C_e x_e`.

Every reported radius encloses the explicitly recomputed residual
`sum_e w_e (E_e[d]-E_e[j]) x_e`. A token is Grade B2 only when the strict
lower margin is positive for all 248,319 competitors. Equality is ambiguous;
lowest token ID wins an exact tie.

Randomized factor construction is direction finding only. Approximate singular
values, training loss, shadow agreement, and top-K clearance are never used as
soundness arguments. Intersections use `max(lower)` and `min(upper)`; a
negative-width intersection is a blocking error.

