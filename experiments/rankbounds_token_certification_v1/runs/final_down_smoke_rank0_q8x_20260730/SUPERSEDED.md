# Superseded

This correctness-only run is not scientific evidence and must not be included
in aggregates.

Although projection inputs already used the reconstructed dynamic-Q8 target
semantics, its final hidden centre was derived by subtracting the captured
exact routed aggregate from captured `l_out-39`. That unnecessarily depended
on the exact approximated target value and did not reproduce the graph's two
binary32 additions.

The corrected engine uses only captured `attn_residual-39` and
`ffn_shexp_gated-39` as exact operands and evaluates:

1. `ffn_out = f32(shadow_routed + shared_gated)`
2. `l_out = f32(ffn_out + attn_residual)`

with outward error terms after both additions. The original row was already
unauthorized and issued no certificate.
