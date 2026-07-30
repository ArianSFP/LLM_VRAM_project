# Post-Upgrade Recertification

Screening on the current Ryzen 5 2600 / 31.95-GiB RAM / RTX 3060 system is not
production-backend validation. Repeat the following on the upgraded target
before making deployment or throughput claims.

## 1. Copy the isolated experiment, not the GGUF

Keep the authoritative model at the intended target path and verify the same
digest:

```powershell
$work = "C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_nvme_sealing_v1"
$model = "C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf"
$expected = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
$actual = (Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $expected) { throw "Wrong model SHA-256: $actual" }
Set-Location $work
$py = Join-Path $work ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $py -PathType Leaf)) {
    $py = (
        "C:\Users\arian\LLM_VRAM_project\" +
        "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
    )
}
if (-not (Test-Path -LiteralPath $py -PathType Leaf)) {
    throw "Pass an isolated Python executable after creating WORK_DIR\.venv."
}
$env:PYTHONPATH = (Join-Path $work "src")
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:TEMP = (Join-Path $work "tmp")
$env:TMP = $env:TEMP
```

Do not alter the GGUF, corpus, or fixed split assignments.

## 2. Rebuild the trace backend at the pinned commit

```powershell
& ".\scripts\build_trace_backend.ps1" -Jobs 4
& ".\build\llama-ranktrace\bin\llama-ranktrace.exe" --version
& ".\build\llama-ranktrace\bin\llama-ranktrace.exe" --self-test
```

The reported llama.cpp commit must be:

```text
0e4a0362239713ea95a6864a17a8de4b0ad90d62
```

If the production backend requires a newer commit, treat that as a separate
backend and repeat enumeration, semantic validation, and all calibration.

## 3. Repeat graph enumeration and backend agreement

```powershell
$stamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")
$stageA = Join-Path $PWD "traces\recert_${stamp}_stage_a"
$mapDir = Join-Path $PWD "artifacts\recert_${stamp}_capture_maps"
$stageB = Join-Path $PWD "traces\recert_${stamp}_stage_b"
$stageC = Join-Path $PWD "traces\recert_${stamp}_stage_c_8pos"

& ".\scripts\enumerate_graph.ps1" `
    -OutputDir $stageA `
    -SequenceId "prose_train_01"
& $py -B -m rankbounds_nvme.graph_semantics `
    --enumeration $stageA `
    --output $mapDir

# Review graph_semantic_approval.json and both generated capture maps.
& ".\scripts\capture_smoke.ps1" `
    -OutputDir $stageB `
    -CaptureMap (Join-Path $mapDir "capture_map_compact.json") `
    -SequenceId "prose_train_01"
& ".\scripts\capture_calibration.ps1" `
    -OutputDir $stageC `
    -CaptureMap (Join-Path $mapDir "capture_map_calibration_full.json") `
    -SequenceIds @(
        "prose_train_01",
        "instruction_val_01",
        "technical_test_01",
        "factual_test_01"
    ) `
    -TokensPerSequence 2
```

Run the same teacher-forced prompt/continuation pairs from
`corpus/screening_sequences.jsonl`. Compare callback disabled and enabled
runs for committed token IDs, final checksum/logits, exact-match fraction,
absolute/relative differences, and ULP p50/p90/p99/max. Dropped records must
remain zero. Record observed differences, a conservative empirical envelope,
and any proven analytical envelope separately.

## 4. Capture independent held-out traffic

Preserve every existing sequence assignment in `config/corpus_splits.json`.
Prefer adding new independently authored sequences to the same split classes
before adding many adjacent tokens. The first command captures 64 total tokens
as an operational gate; with the present 4/2/2 sequence split, it contains
only 16 held-out test tokens and is not the final recertification sample:

```powershell
$screeningSequences = @(
    "prose_train_01",
    "code_train_01",
    "math_train_01",
    "dialogue_train_01",
    "instruction_val_01",
    "structured_val_01",
    "technical_test_01",
    "factual_test_01"
)
$stageE = Join-Path $PWD "traces\recert_${stamp}_stage_e_64tok"
& ".\scripts\capture_screening.ps1" `
    -OutputDir $stageE `
    -CaptureMap (Join-Path $mapDir "capture_map_compact.json") `
    -TotalCommittedTokens 64 `
    -SequenceIds $screeningSequences `
    -ExpansionApproved
```

For the present eight-sequence corpus, capture 256 total tokens after the gate
passes. That yields 64 held-out test tokens. To claim 256 held-out tokens,
either expand the independent test corpus or increase the total capture while
preserving whole-sequence splits; do not relabel total tokens as held-out
tokens:

```powershell
$stageFStamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")
$stageF = Join-Path $PWD "traces\recert_${stageFStamp}_stage_f_256tok"
& ".\scripts\capture_screening.ps1" `
    -OutputDir $stageF `
    -CaptureMap (Join-Path $mapDir "capture_map_compact.json") `
    -TotalCommittedTokens 256 `
    -SequenceIds $screeningSequences `
    -ExpansionApproved
```

## 5. Establish the fresh contract and assemble immutable v2 traces

First compute callback equivalence from one of the fresh disabled/enabled
calibration pairs. This command writes the numeric CSV and Markdown evidence;
it does not edit either raw capture:

```powershell
$equivalenceDir = Join-Path $PWD `
    "runs\recert_${stamp}_instrumentation_equivalence"
$disabled = Join-Path $stageC `
    "prose_train_01\callback_disabled"
$enabled = Join-Path $stageC `
    "prose_train_01\callback_enabled"
& $py -B -c (
    "from rankbounds_nvme.backend_compare import " +
    "write_instrumentation_equivalence as w; " +
    "w(r'$disabled', r'$enabled', r'$equivalenceDir')"
)
if ($LASTEXITCODE -ne 0) {
    throw "Fresh callback-equivalence comparison failed."
}
```

Review the new graph approval, capture maps, and comparison. For the pinned
commit and the same CPU build flags, create a new immutable assembly contract
that reuses only the reviewed semantic prose—not the old empirical comparison:

```powershell
$semanticTemplate = Get-Content `
    ".\config\assembly_contract.json" -Raw | ConvertFrom-Json
$comparison = Import-Csv (
    Join-Path $equivalenceDir "backend_calibration.csv"
) | Select-Object -First 1
if ($comparison.status -ne "pass" -or
    [int]$comparison.dropped_records -ne 0) {
    throw "The fresh comparison is not eligible for scientific assembly."
}
$callbackComparison = [ordered]@{
    status = [string]$comparison.status
    sequence_id = [string]$comparison.sequence_id
    committed_tokens = [int]$comparison.committed_tokens
    committed_token_ids_match = [bool]::Parse(
        [string]$comparison.committed_token_ids_match
    )
    final_output_checksum_match = [bool]::Parse(
        [string]$comparison.final_output_checksum_match
    )
    dtype = [string]$comparison.dtype
    values = [int64]$comparison.values
    exact_match_fraction = [double]$comparison.exact_match_fraction
    max_abs_difference = [double]$comparison.max_abs_difference
    max_relative_difference = [double]$comparison.max_relative_difference
    ulp_p50 = [double]$comparison.ulp_p50
    ulp_p90 = [double]$comparison.ulp_p90
    ulp_p99 = [double]$comparison.ulp_p99
    maximum_ulp = [int64]$comparison.maximum_ulp
    queue_stalls = [int64]$comparison.queue_stalls
    dropped_records = [int64]$comparison.dropped_records
    observed_backend_difference = [double](
        $comparison.observed_backend_difference
    )
    conservative_empirical_envelope = [double](
        $comparison.conservative_empirical_envelope
    )
    proven_analytical_envelope = [string](
        $comparison.proven_analytical_envelope
    )
}
$contractPayload = [ordered]@{
    schema = "rankbounds-qwen-assembly-contract-v1"
    callback_comparison = $callbackComparison
    routing_weight_normalization_scaling_point = [string](
        $semanticTemplate.routing_weight_normalization_scaling_point
    )
    gate_up_fusion_semantics = [string](
        $semanticTemplate.gate_up_fusion_semantics
    )
    swiglu_materialization_semantics = [string](
        $semanticTemplate.swiglu_materialization_semantics
    )
    down_reduction_semantics = [string](
        $semanticTemplate.down_reduction_semantics
    )
    target_output_dtype = [string]$semanticTemplate.target_output_dtype
    build_flags = @($semanticTemplate.build_flags)
}
$recertContract = Join-Path $PWD `
    "config\recert_${stamp}_assembly_contract.json"
if (Test-Path -LiteralPath $recertContract) {
    throw "Refusing to overwrite immutable contract: $recertContract"
}
$contractPayload | ConvertTo-Json -Depth 8 |
    Set-Content -LiteralPath $recertContract -Encoding utf8
```

If enumeration or source inspection shows different semantics, stop and edit
the new contract to the reviewed facts before assembly. Do not copy semantic
claims across a changed llama.cpp commit.

Assemble each whole sequence separately, then merge without crossing sequence
boundaries:

```powershell
$calibrationSequences = @(
    "prose_train_01",
    "instruction_val_01",
    "technical_test_01",
    "factual_test_01"
)
$calibrationParts = Join-Path $PWD `
    "traces\recert_${stamp}_v2_calibration_parts"
foreach ($sequence in $calibrationSequences) {
    $raw = Join-Path $stageC "$sequence\callback_enabled"
    $output = Join-Path $calibrationParts $sequence
    & $py -B -m rankbounds_nvme.cli assemble-raw-trace `
        --raw $raw `
        --output $output `
        --capture-mode calibration_full `
        --contract $recertContract
    if ($LASTEXITCODE -ne 0) {
        throw "Calibration assembly failed for $sequence"
    }
}
$mergedCalibration = Join-Path $PWD `
    "traces\recert_${stamp}_v2_calibration_4seq_8pos"
$calibrationMergeArguments = @()
foreach ($sequence in $calibrationSequences) {
    $calibrationMergeArguments += @(
        "--manifest",
        (Join-Path $calibrationParts "$sequence\manifest.json")
    )
}
& $py -B -m rankbounds_nvme.trace_merge `
    @calibrationMergeArguments `
    --output $mergedCalibration
if ($LASTEXITCODE -ne 0) { throw "Calibration merge failed." }

$compactParts = Join-Path $PWD `
    "traces\recert_${stageFStamp}_v2_compact_parts"
foreach ($sequence in $screeningSequences) {
    $raw = Join-Path $stageF $sequence
    $output = Join-Path $compactParts $sequence
    & $py -B -m rankbounds_nvme.cli assemble-raw-trace `
        --raw $raw `
        --output $output `
        --capture-mode compact `
        --contract $recertContract
    if ($LASTEXITCODE -ne 0) {
        throw "Compact assembly failed for $sequence"
    }
}
$mergedCompact = Join-Path $PWD `
    "traces\recert_${stageFStamp}_v2_compact_8seq_256tok"
$compactMergeArguments = @()
foreach ($sequence in $screeningSequences) {
    $compactMergeArguments += @(
        "--manifest",
        (Join-Path $compactParts "$sequence\manifest.json")
    )
}
& $py -B -m rankbounds_nvme.trace_merge `
    @compactMergeArguments `
    --output $mergedCompact
if ($LASTEXITCODE -ne 0) { throw "Compact merge failed." }

$compactManifest = Join-Path $mergedCompact "manifest.json"
$calibrationManifest = Join-Path $mergedCalibration "manifest.json"
& $py -B -m rankbounds_nvme.cli trace-v2-check `
    --manifest $compactManifest `
    --model-sha256 $expected
if ($LASTEXITCODE -ne 0) { throw "Compact v2 validation failed." }
& $py -B -m rankbounds_nvme.cli trace-v2-check `
    --manifest $calibrationManifest `
    --model-sha256 $expected
if ($LASTEXITCODE -ne 0) { throw "Calibration v2 validation failed." }
```

If only the 64-token operational gate was approved, replace `$stageF` with
`$stageE` and label the resulting sample accordingly; it is not a 256-token
recertification.

## 6. Compare activation distributions

For current and upgraded compact manifests, compare by split/layer/projection:

- activation norm and `x_perp`-norm deciles;
- selected-expert and routing-weight distributions;
- prompt domain, context length, and token position;
- expert routing frequency;
- raw dtype and backend operation identifiers.

Record distribution distances and plots. Do not pool current and upgraded
activations into an unlabelled curve.

## 7. Rerun selected Pareto points

```powershell
$recertRun = Join-Path $PWD (
    "runs\" + [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ") +
    "_post_upgrade_recertification"
)
& ".\scripts\run_sealing_screen.ps1" `
    -Manifest $compactManifest `
    -CalibrationManifest $calibrationManifest `
    -OutputDir $recertRun `
    -Ranks @(0, 4, 8, 16, 32, 64, 128, 256) `
    -CoefficientPrecisions @(64, 32, 16, 8, 4) `
    -BasisMethods @(
        "activation_pca",
        "residual_svd",
        "joint_greedy",
        "random_control"
    ) `
    -Codecs @(
        "high2_centered",
        "four_level_exact_residual",
        "high2_trunc"
    )
```

Use the same model SHA, codecs, basis methods, cumulative ranks, coefficient
precisions, target dtypes, 2,000 sequence-cluster bootstrap replicates, and
fixed splits. Train bases on training sequences, choose operating points on
validation sequences, then evaluate untouched test sequences once.

Confirm zero:

- interval-containment failures;
- sealed-rounding mismatches;
- exact-row fallback mismatches;
- mixed sealed/fallback double-counting failures;
- routed aggregate containment failures;
- trace semantic/checksum failures;
- resume/non-resume differences.

## 8. Measure production kernels separately

On the upgraded backend, measure without the trace callback:

1. coefficient decode and rank-band correction kernels;
2. interval/seal decision kernels;
3. packed exact-row repair kernels for 2048- and 512-wide rows;
4. whole-projection and whole-expert fallback;
5. direct CPU exact-output repair, reporting MACs, CPU time, output bytes, and
   synchronization separately;
6. PCIe payload, latency, overlap, and synchronization;
7. end-to-end tokens/second with the selected policy.

Do not convert CPU time/MACs into bytes unless the conversion model is stated
and the original quantities remain reported.

## 9. Recalculate complete memory residency

Include Q8FP2 routed base, non-expert backbone, bases, coefficient payload,
row scales, radii, selector/mask/index buffers, KV/recurrent cache, runtime
scratch, and safety allowance. Evaluate all five metadata residency scenarios.
State which components prevent a 12-GiB fit; do not infer fit from expert
weights alone.

## 10. Final reproduction statement

The upgraded report must explicitly state whether:

- the current-machine activation and traffic conclusions reproduce;
- the same held-out operating point remains Pareto-optimal;
- all soundness checks remain at zero;
- production kernel and end-to-end measurements support the screening
  conclusion;
- the complete resident design fits target VRAM.

Only then may evidence be labelled `production_backend_validated`.
