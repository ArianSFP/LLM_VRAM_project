# Backend contract

## Authenticated smoke backend

The one-token trace was produced by pinned llama.cpp commit
`0e4a0362239713ea95a6864a17a8de4b0ad90d62` on a single CPU thread. It is an
empirical reference backend, not the eventual GPU implementation.

The routed DOWN operation is `MUL_MAT_ID` with Q8_0 expert weights and dynamic
Q8_0 activations. The manifest requests and verifies
`ggml_vec_dot_q8_0_q8_0 AVX2/FMA`, disables CPU repacking, and pins
round-to-nearest ties-to-even with FTZ and DAZ disabled. The callback cannot
observe kernel fusion, so the exact source/dispatch binding remains part of
the contract.

## Tensor and operation order

- Logical selected-expert DOWN output: `[8, 2048]` in authenticated slot order.
- Logical materialized DOWN input: `[8, 512]` in the same slot order.
- Route weights: eight float32 words from `ffn_moe_weights_norm`.
- Route multiply: float32 elementwise multiplication.
- Route reduction: seven float32 ADD nodes, left fold slots 0 through 7.
- MoE add: routed aggregate plus the exact shared-expert gated output.
- Residual add: MoE output plus the captured pre-MoE residual stream.
- Layer boundary: 2,048 float32 stored words. The target dtype is therefore
  float32 for this backend/trace; it was not assumed from model metadata.

Offline CPU recomputation reproduced the route multiply, all seven ADD nodes,
the shared add, and the residual add bit-for-bit at both layer 38 and layer 39.
The separately built helper at pinned llama.cpp commit `0e4a0362...` also
reproduced all 32,768 selected-expert row coordinates and all six aggregate/add
vectors exactly. This pins the CPU sparse-row contract for the smoke trace.
It remains offline evidence: a GPU port must reproduce the dynamic Q8_0
activation quantizer and the Q8_0-by-Q8_0 block-dot order before Grade C.

## Ordered `z` representation

There is no single materialized backend tensor containing every contribution
except routed DOWN. For each smoke layer the authenticated components are the
pre-MoE residual (`attn_residual`) and shared-expert gated output
(`ffn_shexp_gated`). A Grade-C implementation must preserve the actual order:

```text
moe_output = float32(routed_aggregate + shared_gated)
hidden     = float32(moe_output + pre_moe_residual)
```

Subtracting routed output from a post-add tensor is not accepted as an
authoritative reconstruction of `z`.

## Cache contract

Layer 39 stores K and V in binary16. K raw axes map from
`[width, head, token]`; V maps from `[token, head, width]`, as proven by their
different byte strides. The authenticated current row is index 22, logical
context length is 23, and inactive rows are masked. The current K and V cache
words exactly match binary16 ties-to-even conversion of the captured pre-store
float32 values.

## Intended GPU runtime

No CPU matrix/vector arithmetic in these diagnostics is assigned to the
proposed runtime. The GPU implementation must reproduce this ordering or use a
sound arithmetic envelope. Host work is limited to row selection/packing,
page/cache metadata, DMA submission, and counters/masks.
