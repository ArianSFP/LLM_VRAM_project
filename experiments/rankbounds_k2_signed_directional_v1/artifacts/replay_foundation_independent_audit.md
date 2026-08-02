# Independent replay-foundation audit

Status: **FOUNDATION ONLY — GENUINE TWO-LAYER REPLAY IS NOT YET IMPLEMENTED**

This audit is read-only with respect to `src/gguf_tensor_reader.py` and
`src/two_layer_replay.py`. It compares those files with the authenticated
fresh graph enumeration and pinned llama.cpp CPU implementation. It does not
open a scientific activation payload and makes no replay, VJP, or evidence-
grade claim.

## Audited snapshots

- `src/gguf_tensor_reader.py` SHA-256:
  `178b1d9e720b390f2b2698ad37fcea4ba0f167daf313e93e548c438d7628bffd`
- `src/two_layer_replay.py` SHA-256:
  `fbbcf0d5564d9428cebe2fe6fad9d4d4571723d4a22e7b815a1f561247f0bd8f`
- `traces/graph_enumeration/smoke-20260802-01/graph.jsonl` SHA-256:
  `0710daae69e4065fc41a54040b2e8bd79377b22af68b754272062941f2d0560d`
- llama.cpp commit: `0e4a0362239713ea95a6864a17a8de4b0ad90d62`

## What is sound as a controlled foundation

1. The GGUF Q8_0 logical-row convention is correct for the authenticated
   expert tensors: GGML `ne0` is the contiguous input width, `ne1` is the
   output-row dimension, and `ne2` is the expert dimension. The gate/up reader
   therefore yields `[512, 2048]` and down yields `[2048, 512]`.

2. Q8_0 blocks are decoded as one binary16 scale plus 32 signed int8 codes.
   Row and expert offsets in `gguf_tensor_reader.py:610-671` agree with the
   authenticated GGUF dimensions.

3. Payload access is read-only and bounded. The reader maps only a requested
   byte span (`gguf_tensor_reader.py:575-593`), enforces encoded/dequantized
   request caps (`gguf_tensor_reader.py:595-601`), and offers row-chunked
   matvecs (`gguf_tensor_reader.py:711-781`). It does not dequantize the whole
   model. The configured dequantized-byte cap is an output-size cap, not a
   process-peak cap: Q8 conversion temporarily holds encoded bytes, converted
   codes, and the result, so peak transient memory can exceed that cap by a
   bounded constant factor.

4. The numerical primitives deliberately label themselves controlled math,
   not genuine replay (`two_layer_replay.py:30-36`). That conservative label
   is correct.

## Blocking gaps before Stage 2 can pass

### B1. No activation-payload decoder or end-to-end raw-trace assembly

`TraceBoundaryStore` accepts already-materialized NumPy arrays
(`two_layer_replay.py:895-932`), but no production code opens `tensors.bin`,
authenticates each payload span/hash, decodes dtype/shape/strides, or constructs
those values. `audit_captured_metadata_against_map` explicitly does not open
payloads (`k2_trace_adapter.py:521-531`) and reports zero payload values read
(`k2_trace_adapter.py:623-631`). Repository references to
`TraceBoundaryValue` and the replay entry points are currently limited to
controlled tests.

This is especially important because captured GGML views are not necessarily
packed. For example, graph ordinal 3696 (`Qcur_reshaped-39`) has shape
`[256,16,1,1]`, strides `[4,2048,32768,32768]`, and byte count 31,744. A flat
reshape would include the interleaved gate gaps and is wrong. Payload assembly
must construct a stride-aware view, then copy only the logical elements into a
bounded canonical array.

### B2. No complete layer-38-to-logits replay driver

The highest-level block helper begins from an already-computed attention
output and receives the MoE as an arbitrary callback
(`two_layer_replay.py:1066-1083`). There is no driver that consumes the exact
layer-38 entrance at graph ordinal 3593, loads the authenticated GGUF tensors,
runs the layer-38 convolution/GDN/state update, runs both complete MoEs, runs
the layer-39 KV attention, and reaches graph ordinal 3776. No replay script
uses the new reader and replay modules together.

Consequently the observed operations are present only as disconnected
controlled primitives. Boundary-by-boundary agreement over the actual graph
has not been measured.

### B3. Layer-39 cache interface does not match the captured graph

The observed graph writes current K and V with `SET_ROWS` at ordinals 3708 and
3712, then its attention score/value contractions consume post-update cache
views at ordinals 3714 and 3716. In contrast,
`full_attention_kv_step_float64` accepts caches named `*_before` and appends
the current K/V (`two_layer_replay.py:547-576`). The frozen callback span does
not contain a pre-update cache leaf payload.

The adapter must therefore do one of the following, with an authenticated
position/index contract:

- separately capture genuine pre-update cache state; or
- decode the post-update caches and replay attention without appending current
  K/V a second time.

Passing the captured post-update cache to the current function would duplicate
the current token.

### B4. Attention mask, cache write indices, and IMRoPE inputs are unresolved

The graph has scientific inputs that are source leaves rather than callback
nodes:

- both ROPE nodes (ordinals 3699 and 3706) consume `leaf_70`;
- K/V `SET_ROWS` consume `leaf_74` and `leaf_76`;
- softmax ordinal 3720 consumes `attn_inp_kq_mask`.

The capture map cannot recover those leaf values merely by capturing the
downstream result. `apply_authenticated_rope_float64` correctly refuses to
guess and requires explicit pairs/cosines/sines (`two_layer_replay.py:324-360`),
but no implementation derives and authenticates them from the Qwen IMRoPE
metadata and absolute position. `full_attention_kv_step_float64` defaults to a
zero mask (`two_layer_replay.py:578-589`); that default is invalid for this
256-slot cache because unused slots must remain masked.

Raw tensor metadata contains absolute position and context length, but
`TensorMetadataRecord` drops both (`k2_trace_adapter.py:106-116` and
`k2_trace_adapter.py:635-685`). A genuine assembler must preserve these fields
and bind them to the cache-index/mask/RoPE derivation, or capture the relevant
input leaves through a backend extension.

### B5. GATED_DELTA_NET state orientation is not specified or tested

The pinned CPU kernel documents that its state is stored transposed:
`s_out[j*S_v + i] = S[i][j]` (pinned `ggml-cpu/ops.cpp:10839-10840`). The
captured `state_predelta-38` at ordinal 3634 has GGML shape
`[128,128,32,1]` and strides `[4,512,65536,2097152]`; a standard reversed-
dimension NumPy view is therefore `[head,j,i] = S[i,j]`, not conventional
`[head,i,j] = S[i,j]`.

The continuous primitive uses conventional matrix expressions
`k @ current`, `outer(k, delta)`, and `q @ current`
(`two_layer_replay.py:418-432`), while `replay_layer38_gdn_from_trace` passes
the supplied state through unchanged (`two_layer_replay.py:985-1000`). This is
correct only if payload assembly explicitly transposes the final two axes on
input and reverses that transform when comparing captured state output.

The existing controlled GDN test starts from an all-zero state, so it cannot
detect an orientation error. A deterministic non-symmetric-state test against
the pinned scalar kernel is required.

### B6. Required Stage-2 audit statistics are incomplete

`compare_captured_boundary` reports exact-match fraction and only maximum
absolute/relative errors (`two_layer_replay.py:1027-1055`). Stage 2 requires
boundary-level absolute/relative distributions and ULP statistics. No ULP
comparison is implemented here, and no empirical-backend replay contract is
executed. The continuous float64 path must remain separate from a backend-
arithmetic comparison.

## Non-blocking hardening observations

- `_encoded_bytes` checks total element-count divisibility by a quantization
  block (`gguf_tensor_reader.py:296-310`), whereas GGML row layout requires
  `ne0` itself to be block-aligned. `read_rows` later enforces `ne0`, and the
  authoritative model is valid, but malformed GGUF indexing should fail at
  index construction rather than only at row access.
- `validate_qwen35moe_geometry` validates the principal geometry/tensors but
  not all arithmetic metadata needed for replay (RMS epsilon, head counts,
  IMRoPE sections/base, attention scale fallback, SSM geometry, and context
  cache contract). Those values are present in the authenticated backend log
  and must be resolved into replay provenance rather than supplied as
  unchecked defaults.

## Verdict

The files are useful, fail-closed controlled foundations and do not violate
the low-memory contract. They are **not** an offline two-layer replay yet.
Stage 2 remains blocked until B1-B5 are implemented and genuine captured
payloads pass every boundary comparison; B6 is then required for the mandated
audit report.
