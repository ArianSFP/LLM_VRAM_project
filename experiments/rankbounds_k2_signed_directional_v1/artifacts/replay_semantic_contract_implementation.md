# Replay semantic-contract implementation

Status: **CONTROLLED FOUNDATION ONLY — NO GENUINE TWO-LAYER REPLAY CLAIM**

This change resolves four concrete semantic gaps from
`replay_foundation_independent_audit.md` without opening or assembling a
scientific activation payload.

## Implemented

1. Layer-38 GATED_DELTA_NET state now has explicit adapters between pinned
   captured storage (`[head,j,i] = S[i,j]`) and the logical replay matrix
   (`[head,i,j] = S[i,j]`). The trace entry point applies the captured-to-
   logical adapter. An independent non-symmetric scalar-order test operates
   directly in the pinned captured orientation, so a missing transpose cannot
   pass through a symmetric or zero fixture.

2. Layer-39 has a separate post-update K/V-cache attention path matching the
   enumerated graph order. It never concatenates current K/V. It requires an
   explicit authenticated position/context/write-index contract, verifies the
   cache capacity and active slots, and checks that the current K/V are already
   present at the declared write row after conversion to the captured cache
   dtype. The contract separately requires canonical content hashes for the
   exact context-length input, K-cache write-index leaf, and V-cache write-index
   leaf; metadata-derived substitutes are rejected.

3. The trace-driven layer-39 entry point requires position-bound authenticated
   RoPE factors, an authenticated cache context, and a position-bound
   authenticated additive mask. It has no guessed RoPE inputs and no zero-mask
   default. The mask must hide every inactive cache slot and leave every
   active one-token slot finite. The exact RoPE position-input and mask arrays
   each carry and verify a canonical logical-content SHA-256 in addition to
   their immutable source-record SHA-256.
   The older pre-update helper remains clearly labelled as a controlled unit-
   test primitive and is not used by the trace entry point.

4. Boundary comparisons now report mean/p50/p90/p99/max absolute and relative
   errors plus float32 ULP p50/p90/p99/max. Signed zero is normalized for the
   ULP metric, and non-floating or float32-nonfinite inputs fail closed.

## Still blocking genuine replay

- No production payload assembler has yet authenticated and decoded the
  stride-aware tensor spans into these canonical arrays.
- The actual RoPE leaf, attention mask, K/V write-index leaves, absolute
  position, and context length still must be captured or derived and bound to
  immutable hashes. The new APIs reject their absence; they do not invent
  them.
- Genuine layer-38 recurrent-state before/after values have not yet exercised
  the transpose adapters.
- Genuine layer-39 post-update cache views have not yet exercised the cache
  contract or yielded boundary error/ULP distributions.
- Therefore Stage 2 replay and Gate A remain blocked pending genuine capture,
  payload authentication, canonicalization, and boundary-by-boundary audit.

## Validation file

`tests/test_replay_semantic_contracts.py` contains the deterministic semantic
tests. Full execution must use `python -B` with `PYTHONDONTWRITEBYTECODE=1`.
