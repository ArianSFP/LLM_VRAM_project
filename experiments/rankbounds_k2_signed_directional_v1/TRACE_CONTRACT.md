# Trace contract

## Identity and scope

Every trace shard binds the model SHA-256, llama.cpp commit, build flags,
operation graph identity, sequence ID, teacher-forced token position, and a
checksum for every payload.  Scientific traces are immutable after commit.
Timing measurements exclude callback-enabled captures (`used_for_timing=false`).

The required smoke trace begins at the complete layer-38 input and includes
all forward values needed to replay layers 38 and 39 and the final head.  The
capture is graph-enumerated; names are not assumed unique.  A tensor identity
is the tuple `(token, callback ordinal, name, op, dtype, shape, strides,
sources)`.  Ordinal-qualified identities are mandatory because the observed
graph repeats norm, K/V-cache, and routed-slot names.

## Required state

Layer 38 is an observed gated-delta/recurrent block.  Its complete residual
input, normalization boundaries, convolution state, SSM state before and
after update, recurrent intermediates and output, residual additions, router,
selected routed and shared experts, and layer output are required.

Layer 39 is an observed attention block.  Its complete residual input,
normalization boundaries, Q/K/V values, cache views and updates, attention
scores/probabilities/output, residual additions, router, selected routed and
shared experts, and layer output are required.  The final RMSNorm boundaries,
full logits or a lossless reproduction path, greedy token, competitor margins,
and tie rule are required.

## Validation and failure

Callback-disabled and callback-enabled runs use the identical fixed sequence.
Token IDs, full logits, recurrent state, routed aggregates, and final hidden
state are compared with absolute, relative, exact-match, and ULP statistics.
Dropped records must be zero.  Any unexpected output change, missing state,
ambiguous tensor identity, checksum error, or payload truncation blocks the
trace from scientific use.

### Independent callback-disabled reference

At pinned llama.cpp commit `0e4a0362239713ea95a6864a17a8de4b0ad90d62`,
the public API cannot expose the six internal reference boundaries while
`llama_context_params.cb_eval` is null.  `llama_decode()` retains the
`llm_graph_result`, computation graph, and backend scheduler inside the opaque
`llama_context`; it copies out logits and explicitly requested embeddings only.
Reading an intermediate after `llama_decode()` would not be safe even with a
tensor pointer because the graph allocator reuses an intermediate's storage
after its last consumer.

A strict independent reference therefore requires a pinned source-local hook,
not a name lookup after decode and not a second `cb_eval` callback.  The hook
must:

1. Select the six boundaries by fresh local ordinal plus complete graph
   identity before `ggml_backend_sched_alloc_graph()`.
2. Mark each selected tensor, and the root of every `view_src` chain, as a
   graph output so its storage cannot be reused.
3. Apply identical output-retention flags in callback-disabled and
   callback-enabled runs, so the scheduler callback is the only instrumentation
   difference under test.
4. Synchronize after the complete graph compute and copy the retained tensors
   through a distinct post-graph output hook.  The disabled run must still
   record `cb_eval = null`.
5. Declare the mechanism and retained identities in the manifest, and fail if
   any expected output is absent, duplicated, mutated, or not copied exactly
   once per committed token.

The pinned backend now implements this post-graph hook. In paired run
`retained-20260802-01`, all 15 retained/callback/direct comparisons were exact:
maximum absolute error, relative error, and ULP distance were zero; committed
and greedy tokens matched; and all four writer queues reported zero dropped
records. This authorizes scientific use of the callback instrumentation. It
does not, by itself, prove that the suffix replay implementation is correct.

The inherited 128-position corpus remains read-only.  It contains a complete
layer-39 local MoE/final-head view but only `l_out-38` for layer 38; it cannot
be relabelled as a genuine two-layer trace.

## Raw payload assembly boundary

`llama-ranktrace-raw-v1` is an intermediate format, not a scientific trace.
The only accepted callback-payload assembly path is
`src/raw_capture_assembler.py`. It requires an externally recorded
`manifest.json` SHA-256; a digest stored only beside the data is not a trust
anchor. The assembler then verifies:

1. the pinned model SHA-256 and llama.cpp commit, complete teacher-forced
   execution, ordinal/full-identity selection, zero dropped records, and the
   read-only mmap/open policy;
2. the size and SHA-256 of every `raw_files` entry and rejection of path
   traversal, symlinks/reparse points, and file aliases;
3. every nonblank `tensors.jsonl` record, capture-spec identity, per-token
   ordinal multiplicity, token/context metadata, payload file/offset/length,
   and per-payload SHA-256;
4. global non-overlap, in-bounds spans, and exact authenticated coverage of
   `tensors.bin`; and
5. dtype, four-axis shape, and byte strides.

GGML views are physical byte spans and need not be packed. The assembler
preserves axis order `(ne0, ne1, ne2, ne3)`, proves that an affine strided
layout is non-overlapping, and copies its logical values into a read-only
array. It rejects unsupported dtypes, aliasing/broadcast strides, truncated
spans, and layouts for which the proof does not apply. It does not transpose
or attach semantic axis meanings based on a tensor name.

Arrays are addressable by `(token_position, local_graph_ordinal)` and by
`(token_position, semantic_role)`. A semantic-role lookup must resolve to
exactly one tensor. Missing or ambiguous roles are errors; no nearest-name or
shape-based substitution is permitted.

## Callback-invisible replay inputs

Fresh authenticated graph enumeration proves that the layer-39 suffix also
consumes inputs that `cb_eval` does not emit as operation outputs:

| Required semantic role | Authenticated source | Consumer |
| --- | --- | --- |
| `rope_position_input` | `leaf_70`, i32 `[4,1,1,1]`, strides `[4,16,16,16]` | Q and K `ROPE` |
| `k_cache_write_indices` | `leaf_74`, i64 `[1,1,1,1]`, strides `[8,8,8,8]` | K-cache `SET_ROWS` |
| `v_cache_write_indices` | `leaf_76`, i64 `[512,1,1,1]`, strides `[8,4096,4096,4096]` | V-cache `SET_ROWS` |
| `attention_kq_mask` | `attn_inp_kq_mask`, f32 `[256,1,1,1]`, strides `[4,1024,1024,1024]` | attention `SOFT_MAX` |
| `context_length` | exact i64 little-endian scalar, 8 bytes | logical one-past text position |

The fresh paired run `replay-inputs-20260802-01` records these five payloads in
manifest-authenticated `replay_inputs.jsonl` and `replay_inputs.bin` sidecars.
Each token contributes exactly five records and 5,152 payload bytes. Every
record binds its semantic role, consumer ordinal(s), consumer identities,
source identity where the graph exposes one, dtype, shape, byte strides,
payload offset/length/hash, graph hash, and capture-map hash. The shared RoPE
payload is captured at the Q consumer and read again at the K consumer; any
difference fails the capture.

The exact logical `context_length` is `absolute_position + 1` for this
single-sequence, batch-one teacher-forced contract. It is deliberately kept
distinct from the allocated attention-mask/KV extent of 256. The attention
mask may contain negative infinity but must contain neither NaN nor positive
infinity.

The independent assembler accepts the sidecars only as part of the complete
raw-file trust boundary. For capture manifest
`915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee`,
it re-authenticated and decoded 174 callback tensors (21,111,260 bytes) and all
five replay inputs (5,152 bytes), with graph SHA
`0710daae69e4065fc41a54040b2e8bd79377b22af68b754272062941f2d0560d`
and canonical capture-map SHA
`2c91822a951bbc7d5f54a83e0d6b7257320724c64e061a7d2e1c9a819b43045b`.
No replay input was missing, so the raw capture is authorized as input to the
fail-closed replay implementation. Replay success remains a separate gate.

## Layer-39 cache axis contract

The authenticated post-update K and V cache views have the same GGML shape
`[256,2,256,1]` but different byte strides, so shape alone must never select a
decoder:

| Cache | Ordinal | Byte strides | Raw axes | Logical `[head,token,width]` mapping |
| --- | ---: | --- | --- | --- |
| K | 3715 | `[2,512,1024,524288]` | `[width,head,token]` | transpose `(1,2,0)` |
| V | 3713 | `[2,262144,1024,524288]` | `[token,head,width]` | transpose `(1,0,2)` |

The V `SET_ROWS` sidecar contains 512 indices satisfying
`index[feature] = 22 + 512 * feature`. On the genuine smoke token, the
value-specific mapping reproduces all 512 captured current-V elements byte
exactly after f16 conversion. Applying the K mapping to V mismatches 510 of
512 elements and is rejected. Separate decoders bind the exact frozen stride
contract; neither decoder infers axis meaning from shape or tensor name.

## Layer-39 softmax operation boundary

Ordinal 3719 (`kq-39`, `MUL_MAT`, f32 `[256,1,16,1]`) is the exact captured
operand to ordinal 3720 `SOFT_MAX`; its frozen graph-identity SHA-256 is
`a3f6a3fcd1055196476581431f637f708dda248c5072ebcafecaea325027b170`.
An exact-input SOFT_MAX audit must start at this boundary and apply the
authenticated attention mask and scale `0.0625`. It must not recompute the
preceding Q dot K contraction under a different arithmetic contract and call
the combined discrepancy a softmax error.

On the genuine smoke token, float64 softmax from ordinal 3719 matches captured
ordinal 3720 with maximum absolute error `5.651503243164768e-8` (p99
`4.98062913238674e-9`). A float32 NumPy diagnostic has maximum error
`8.940696716308594e-8`. The Q dot K continuous/backend comparison remains a
separate pre-Gate-A boundary diagnostic; the propagated path never resets its
scores or probabilities to the captured values.

## Oracle evidence binding

A Grade-B1 oracle manifest does not authenticate a trace by copying a status
or SHA string. The controlled-fixture loader opens replay and VJP payloads,
verifies byte hashes and controlled schemas, and cross-checks model SHA,
capture-manifest SHA, pinned llama.cpp commit, input authentication, Gate-A
agreement, final model reverification, exact candidate/shadow/authoritative
IDs, and every route/weight/materialized-`x_down` array hash. The VJP evidence
is separately bound to that replay payload, both q families, base margins, and
the deterministic base-model/codec digest.

The required activation contract is
`captured_materialized_selected_routed_swiglu_down_input_not_recomputed`.
Recomputing SwiGLU from a captured MoE input is not an authenticated exact
activation reset. Existing genuine suffix harness/audit artifacts are
pre-Gate-A producer schemas and cannot authorize the oracle. Genuine loading
pins the source parent, source-experiment head, model SHA, and llama.cpp commit,
then stops before any record or traffic access until a dedicated authenticated
builder and factory/proof-token verifier exist.
