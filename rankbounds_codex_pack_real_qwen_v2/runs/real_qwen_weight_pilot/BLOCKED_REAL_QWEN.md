# Blocked Real-Qwen Scientific Run

## Missing resource

A genuine activation/reference trace for the exact model below, or a
trace-only llama.cpp backend capable of capturing it.

- Model: `C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf`
- SHA-256: `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`

The GGUF itself is available and has been used for real-weight T00-T02.

## Exact commands attempted

```powershell
Get-Command llama-cli,llama-server,llama-bench,ollama,lms,cmake,ninja,nvcc,cl,clang,gcc -ErrorAction SilentlyContinue | Select-Object Name,Source,Version
```

Result: no matching executable was found; PowerShell returned exit code 1
with no rows.

```powershell
rg --files -g '*.npz' -g '*.npy' -g '*.h5' -g '*.hdf5' -g '*.parquet' -g '*.safetensors' .
```

Result: no trace-like file was found; `rg` returned exit code 1 with no
matches. A capture/inference command could not be attempted because no
trace-capable backend executable or build toolchain exists locally.

## Files and paths inspected

- Project root: `C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2`
- `QWEN_Q8_GGUF_PATH`: checked by the resolver
- `LLAMA_CPP_ROOT`: checked; no usable checkout was configured
- `llama-cli`, `llama-server`, `llama-bench`, CMake, Ninja, MSVC, GCC,
  Clang, CUDA toolkit, Ollama, and LM Studio: no local trace-capable toolchain
  was found during the environment audit
- Workspace trace formats (`.npz`, `.npy`, HDF5, Parquet, safetensors):
  none supplied

## Valid implemented components

- safe GGUF v2/v3 metadata and tensor parser;
- source-preserving Q8_0 scale-bit/code reader;
- exact Q8FP2 codec splits and real-weight reconstruction diagnostics;
- exact IEEE float16/float32 rounding-cell containment;
- float64 rank/tail/metadata intervals and exact residual-row fallback;
- routed aggregate intervals;
- fixed-basis and path-orthogonal tree structures;
- versioned trace adapter with hash/shape/finite validation;
- T00-T22 schemas and honest header-only blocked tables;
- deterministic unit tests.

The generic training, selector, occurrence-evaluation, and table-writing
libraries are implemented and tested. A concrete trace-to-pilot CLI is not
claimed complete: it must bind to the captured backend arithmetic envelope
and exact tensor semantics after T04 replay agreement is established.

## Exact next action

Pin a current llama.cpp commit supporting `qwen35moe`, build a separate
trace-only executable around `llama_context_params.cb_eval`, and capture only:

```text
attn_post_norm-L
ffn_moe_topk-L
ffn_moe_weights_norm/scaled-L
ffn_moe_gate/up-L or fused ffn_moe_gate_up-L
ffn_moe_swiglu-L
ffn_moe_down-L
ffn_moe_weighted-L
ffn_moe_out-L
```

Preserve dtype bits, dimensions, strides, selected expert IDs, and routing
weights; shard by sequence/layer and checksum every shard. First run an
uninstrumented-versus-callback output comparison. Then validate the resulting
manifest and wire its measured arithmetic envelope into the existing
training/evaluation harness:

```powershell
python -m rankbounds.cli trace-check --manifest <manifest.json>
```

Do not use the trace build for performance timing.
