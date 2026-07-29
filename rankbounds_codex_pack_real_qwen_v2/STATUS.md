# Status

Last updated: 2026-07-29 (Europe/London)

## Current stage

The mathematical core, source-preserving reader, CLI, tests, full real tensor
inventory, and representative real-weight codec comparison are complete.
Activation-dependent pilot/tree science is blocked before T03 because no
genuine trace or trace-capable local backend is available. No sealing-rate or
throughput result has been produced.

## Repository

- Project root:
  `C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2`
- The supplied project pack is not a Git repository, so there is no project
  commit to record. Generated run tables use `git_commit=unversioned`.
- The directory initially contained only the specifications and prompt; there
  was no implementation, trace, configuration, or backend instrumentation.

## Authoritative model

- Absolute path:
  `C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf`
- File size: `36,903,140,320` bytes (`36.903` GB, `34.369` GiB)
- SHA-256:
  `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`
- File signature: `GGUF`
- Source quantization requested by the user: Unsloth
  `Qwen3.6-35B-A3B-Q8_0.gguf`
- GGUF version: 3; data section offset: `10,990,048`; alignment: 32.
- Metadata entries: 54; tensors: 733.
- Actual tensor types: 432 Q8_0 and 301 F32.
- All 120 routed gate/up/down tensors are Q8_0.
- Verified model geometry: 40 layers, 256 routed experts, eight active
  experts, hidden width 2048, expert width 512.
- Gate/up tensors are `[2048,512,256]` in GGML ne-order, giving logical
  per-expert `[512,2048]`; down tensors are `[512,2048,256]`, giving logical
  per-expert `[2048,512]`.
- Each expert projection is 1,114,112 encoded bytes. Routed tensors total
  34,225,520,640 bytes (31.875 GiB).

The model is resolved from `QWEN_Q8_GGUF_PATH` when set. The repository
configuration otherwise points to the absolute path above.

## Machine

- OS: Windows x64, kernel `10.0.26200`
- CPU: AMD Ryzen 5 2600 Six-Core Processor, 12 logical processors
- RAM: `34,300,231,680` bytes (approximately 31.95 GiB)
- GPU: NVIDIA GeForce RTX 3060
- VRAM: `12,288` MiB
- NVIDIA driver: `560.94`
- NVIDIA driver API reports CUDA `12.6`; no CUDA toolkit or `nvcc` is
  installed.
- Current PCIe link: generation 3, width x16

## Runtime and dependencies

- Bundled Python:
  `C:\Users\arian\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe`
- Python version: `3.12.13`
- Available and used: NumPy `2.3.5`, pandas `3.0.1`, Python standard library
  `unittest`
- Not initially available: PyTorch, pytest, scipy, `gguf`, PyYAML,
  safetensors
- The implementation therefore begins with a dependency-light GGUF reader,
  NumPy reference math, CSV/JSON configuration, and `unittest`.
- `llama-cli`, `llama-server`, `ollama`, CMake, and Ninja were not found on
  `PATH`.

## Real activation/backend status

No genuine activation trace was supplied or found in the project. No
trace-capable llama.cpp checkout or executable was initially available.
Consequently:

1. real Q8 weight inventory and decomposition validation can proceed;
2. mathematical-reference unit tests can proceed;
3. real-Qwen sealing statistics cannot be reported until genuine selected
   experts, routing weights, projection inputs, and backend reference outputs
   are captured from this exact model;
4. synthetic activations remain restricted to unit tests and will never be
   emitted as Qwen scientific results.

The implementation includes a versioned trace adapter and strict validator
for backend/arithmetic metadata, per-array dtypes, tensor semantics, checksums,
and the exact Qwen geometry. If a compatible trace backend cannot be obtained
or instrumented, the scientific run terminates with
`BLOCKED_REAL_QWEN.md` rather than substitute random activations.

## Completed real-weight evidence

- Test suite: all tests pass.
- T01: 30,720 per-expert rows covering all layers, experts, and projections.
- T02: 288 rows across three codecs and 96 genuine matrices.
- Real weights validated per codec: 100,663,296.
- Q8 code/dequant reconstruction failures: zero.
- Weight-only primary codec: `high2_centered`.
- Derived routed-base footprint: 10,066,329,600 bytes (9.375 GiB).
- Exact six-bit routed residual payload: 24,159,191,040 bytes (22.5 GiB).
- T16, T18, and T20 are explicitly partial: they contain only valid
  real-weight or controlled correctness evidence available before trace
  replay. They are not claimed as complete activation/performance tables.
- Run directory: `runs/real_qwen_weight_pilot`.

## Blocking scientific dependencies

- Genuine Qwen activation/reference trace for this exact GGUF, or a
  trace-only backend capable of capturing it.
- A documented backend arithmetic contract (dequantization, accumulation
  order, target output dtype, SwiGLU materialization, routing reduction).
- Concrete trace-to-pilot orchestration binding the measured T04 arithmetic
  envelope into the implemented training/evaluation/table libraries. That
  integration cannot be finalized honestly before the captured backend
  semantics are known.

These do not block the completed mathematical core, source-preserving Q8
reader, T00-T02, trace validator, or correctness tests.

## File-level implementation plan

- `rankbounds/gguf.py`: dependency-light GGUF metadata/tensor parser.
- `rankbounds/q8_store.py`: source-preserving Q8_0 expert codes/scales,
  dequantization, inventory, and per-expert addressing.
- `rankbounds/codecs.py`: pluggable exact Q8FP2 codec interface and measured
  decomposition diagnostics.
- `rankbounds/rounding.py`: IEEE float16/float32 rounding cells with explicit
  midpoint inclusion.
- `rankbounds/bounds.py`: orthonormal paths, metadata-error bounds, tail
  radii, outward intervals, seals, exact fallback, and routed aggregation.
- `rankbounds/bases.py`: activation-PCA, residual-SVD, joint greedy, flat, and
  tree basis structures.
- `rankbounds/traces.py`: versioned manifest/shard schema, checksums, and
  semantic validation.
- `rankbounds/tables.py`: mandatory T00-T22 schemas and honest empty-table
  handling for blocked stages.
- `rankbounds/cli.py`: `inspect-model`, `run-weight-stage`, `trace-check`, and
  `self-test` commands. Fixed-pilot/tree routines are library APIs pending the
  real trace/backend contract above.
- `tests/`: deterministic mathematical and real-Q8 adapter tests.
- `config/model.json`: pinned model configuration.
- `runs/<run_id>/`: resolved configuration, provenance, CSV tables, plots,
  summaries, and report.
