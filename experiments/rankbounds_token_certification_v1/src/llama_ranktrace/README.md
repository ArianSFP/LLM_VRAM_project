# llama-ranktrace

This is the trace-only backend for the low-memory NVMe sealing experiment. It
targets llama.cpp commit
`0e4a0362239713ea95a6864a17a8de4b0ad90d62` and uses the commit's actual
`llama_context_params.cb_eval` callback.

The executable deliberately separates discovery from capture:

1. `--mode enumerate` logs every graph node's name, operation, dtype, shape,
   byte strides, sources, inferred layer, contiguity, and conservative
   graph-fusion classification. It returns `false` for every `ask=true`
   callback, so enumeration does not force tensor copies.
2. `--mode capture` accepts only exact tensor names supplied with
   `--capture NAME=ROLE`. There are no regex, glob, prefix, or heuristic capture
   paths. Matching tensors are synchronously copied into owned byte vectors
   before callback return, then passed to a bounded asynchronous writer.
3. `--mode disabled` does not install `cb_eval`; it is the control used for
   instrumentation-equivalence checks.

All inference is CPU-only and teacher-forced, one token per decode call. The
model load mode is read-only mmap; mlock, GPU layer offload, K/Q/V offload,
operation offload, warmup, and free generation are absent or explicitly
disabled.

The direct output is `llama-ranktrace-raw-v1`, not the scientific
`rankbounds-qwen-trace-v2` format. Graph enumeration must be inspected before
exact capture names are chosen. A downstream assembler must validate semantic
roles, shapes, dtypes, all 40 layer records, eight unique selected experts,
checksums, and the model hash before scientific use.

## Exact PowerShell build

Windows script execution policy may reject direct invocation, so use the
process-local bypass below. It does not alter machine or user policy.

```powershell
$Work = 'C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_nvme_sealing_v1'
& "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" `
  -NoProfile -ExecutionPolicy Bypass `
  -File "$Work\scripts\build_trace_backend.ps1" -Jobs 4

$RankTrace = "$Work\build\llama-ranktrace\bin\llama-ranktrace.exe"
& $RankTrace --self-test
& $RankTrace --help
```

The script checks the exact vendor commit, applies or verifies only
`patches\llama_ranktrace.patch`, configures portable GCC/CMake/Ninja entirely
under `tools\w64devkit`, and writes all build products below
`build\llama-ranktrace`.

## Stage A graph enumeration

This performs a genuine model evaluation and can be slow on the current
machine. It was deliberately not run as part of the backend-only build task.
Choose a new output directory for every attempt.

```powershell
$Model = 'C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf'
$GraphOut = "$Work\traces\stage_a_graph_001"
& $RankTrace `
  --mode enumerate `
  --model $Model `
  --output $GraphOut `
  --prompt 'Explain why' `
  --teacher-text ' a bound can certify rounding.' `
  --max-committed-tokens 1 `
  --ctx-size 64 `
  --threads 6 `
  --sample-id 'stage-a-0001' `
  --sequence-id 'stage-a-sequence' `
  --prompt-domain 'mathematical_explanation'
```

The default model hash is the experiment's authoritative SHA-256 and is
verified by streaming the GGUF read-only before load. Do not use
`--skip-model-hash` for scientific runs.

Inspect `graph.jsonl`, select exact names, and then capture into another new
directory:

```powershell
$CaptureOut = "$Work\traces\stage_b_raw_001"
& $RankTrace `
  --mode capture `
  --model $Model `
  --output $CaptureOut `
  --prompt 'Explain why' `
  --teacher-text ' a bound can certify rounding.' `
  --max-committed-tokens 1 `
  --ctx-size 64 `
  --threads 6 `
  --sample-id 'stage-b-0001' `
  --sequence-id 'stage-a-sequence' `
  --prompt-domain 'mathematical_explanation' `
  --capture '<EXACT_ENUMERATED_X_GU_NAME>=x_gu' `
  --capture '<EXACT_ENUMERATED_TOPK_NAME>=selected_experts' `
  --capture '<EXACT_ENUMERATED_WEIGHT_NAME>=routing_weights' `
  --capture '<EXACT_ENUMERATED_X_DOWN_NAME>=x_down'
```

For disabled-versus-enabled ULP calibration, pass `--write-final-logits` to
both the `disabled` control and the otherwise identical `capture` invocation.
The tool emits immutable `final_logits.f32` and `final_logits.jsonl` files with
per-token offsets and SHA-256 values. Every committed raw file is also listed
with byte size and SHA-256 in `manifest.json`.

If Windows available physical RAM falls below the default 4 GiB threshold,
capture stops before the next token and records a resume offset. Re-run the
same model/input/capture arguments with the recorded
`--capture-token-offset N` and a new output directory; prior teacher tokens are
replayed with capture inactive to rebuild the KV state correctly.
