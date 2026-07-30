# Genuine Qwen Trace Capture Contract

## Current blocker

The machine has no installed llama.cpp checkout, compiler toolchain, or
trace-capable executable. Stock prebuilt inference binaries do not emit the
required expert intermediates. The offline adapter is implemented and tested;
the capture producer remains external.

## Recommended backend

Pin a current upstream llama.cpp commit with `qwen35moe` support and build a
separate executable derived from `examples/eval-callback`.

Use `llama_context_params.cb_eval` with a strict `ask=true` filter. Do not use
the stock debug callback unchanged because it can force every graph tensor to
materialize/copy.

Capture these graph tensors for every committed token and layer:

```text
attn_post_norm-{layer}
ffn_moe_topk-{layer}
ffn_moe_weights_norm-{layer} or ffn_moe_weights_scaled-{layer}
ffn_moe_gate-{layer} and ffn_moe_up-{layer}, or fused ffn_moe_gate_up-{layer}
ffn_moe_swiglu-{layer}
ffn_moe_down-{layer}
ffn_moe_weighted-{layer}
ffn_moe_out-{layer}
```

Optional:

```text
ffn_out-{layer}
```

## Semantics that must be recorded

- pinned llama.cpp commit and build flags;
- exact model SHA-256;
- graph tensor name, ggml dtype, dimensions, byte strides, and raw bytes;
- whether gate/up is fused and whether copied views are non-contiguous;
- routing-weight normalization/scaling point;
- SwiGLU materialization point;
- accumulation/reduction backend;
- instrumented and uninstrumented final-output comparison.

The callback selects data to capture only. It never defines sealing
correctness, and the trace build must not be used for timing.

## Storage schema

Write immutable `.npz` shards plus a
`rankbounds-qwen-trace-v1` JSON manifest. Split by sequence and/or layer, record
SHA-256 for every shard, and include:

```text
sample_id, sequence_id, token_position, prompt_domain, context_length, layer,
x_gu, selected_experts, routing_weights, gate_reference, up_reference,
swiglu_reference, down_reference, aggregate_reference
```

The manifest validator also requires:

- backend `name`, pinned `commit`, `build_flags`, nonempty
  `kernel_identifiers`, `arithmetic_contract`, `used_for_timing=false`, and a
  passing `instrumented_output_match` record;
- semantics for `target_dtype`, every array dtype, every captured tensor,
  routing-weight stage, gate/up materialization, and SwiGLU materialization;
- exact model geometry: 40 layers, 256 experts, eight experts/token, hidden
  width 2048, and expert width 512.

`trace-check` validates this contract, but does not produce scientific pilot
tables. After T04 offline replay determines a conservative backend arithmetic
envelope, bind that envelope and the validated shards to the existing
training/evaluation APIs; this trace-to-pilot orchestration remains blocked on
the concrete captured semantics.

Pilot minimum: eight diverse sequences, 256 committed tokens, all 40 layers,
all eight selected experts. Main target: 2,048 committed tokens.

## Hardware-fit plan

The routed expert pool is 31.875 GiB and cannot reside wholly in the local
12 GiB VRAM or 32 GiB RAM. Use mmap, disable warmup, keep MoE tensors on CPU,
and offload the approximately 2.5 GiB non-expert backbone where supported.
Start with context/ubatch 1 and a one-token smoke test. If paging is not
tolerable, capture on a larger-RAM machine using the identical GGUF SHA.

Estimated raw float32 trace volume:

- 256 tokens: approximately 1.25 GiB;
- 2,048 tokens: approximately 10.0 GiB.
