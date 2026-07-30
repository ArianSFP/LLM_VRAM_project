# Reproduction

This document reproduces the currently implemented, isolated workflow. The
current scientific input is the genuine eight-sequence, 16-committed-token
screening trace plus a four-token `calibration_full` trace. Larger capture
stages are optional gated expansions and are not implied by these commands.

Capture and run outputs are immutable or fingerprinted. Always use a new
output directory for a fresh capture or initial sealing run.

## 1. Resolve PowerShell, Python, model, and workspace

```powershell
$work = "C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_nvme_sealing_v1"
$model = "C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf"
$expectedModelSha = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
Set-Location $work

$py = "C:\Users\arian\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if (-not (Test-Path -LiteralPath $py -PathType Leaf)) {
    $localPython = Join-Path $PWD ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $localPython -PathType Leaf) {
        $py = $localPython
    } else {
        $referencePython = (
            "C:\Users\arian\LLM_VRAM_project\" +
            "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
        )
        if (Test-Path -LiteralPath $referencePython -PathType Leaf) {
            $py = $referencePython
        } else {
            $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
            if ($null -eq $pythonCommand) {
                $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
            }
            if ($null -eq $pythonCommand) {
                throw "Python was not found; pass an explicit path."
            }
            $py = $pythonCommand.Source
        }
    }
}

$env:PYTHONPATH = (Join-Path $PWD "src")
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:TEMP = (Join-Path $PWD "tmp")
$env:TMP = $env:TEMP

$actualModelSha = (
    Get-FileHash -LiteralPath $model -Algorithm SHA256
).Hash.ToLowerInvariant()
if ($actualModelSha -ne $expectedModelSha) {
    throw "Wrong model SHA-256: $actualModelSha"
}
```

## 2. Run tests, inspect the GGUF, and build the trace backend

```powershell
& ".\scripts\bootstrap_workspace.ps1" -RunTests -Python $py

& $py -B -m rankbounds_nvme.cli inspect-model `
    --model $model

& ".\scripts\build_trace_backend.ps1" -Jobs 4
```

The build script verifies the pinned llama.cpp commit, applies only the
recorded integration patch, configures a CPU-only build, runs the executable's
no-model self-test, and prints its fixed runtime policy.

## 3. Repeat raw Stage A-D capture into new directories

```powershell
$stamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")
$stageA = Join-Path $PWD "traces\repro_${stamp}_stage_a_enumeration"
$mapDir = Join-Path $PWD "artifacts\repro_${stamp}_capture_maps"
$stageB = Join-Path $PWD "traces\repro_${stamp}_stage_b_smoke"
$stageC = Join-Path $PWD "traces\repro_${stamp}_stage_c_calibration"
$stageD = Join-Path $PWD "traces\repro_${stamp}_stage_d_16tok"

# Stage A: graph enumeration, one committed token.
& ".\scripts\enumerate_graph.ps1" `
    -OutputDir $stageA `
    -SequenceId "prose_train_01"

& $py -B -m rankbounds_nvme.graph_semantics `
    --enumeration $stageA `
    --output $mapDir

# Stop here and review the exact tensor names, shapes, strides, and semantics
# in graph_semantic_approval.json and both generated capture maps.

# Stage B: one-token compact smoke capture.
& ".\scripts\capture_smoke.ps1" `
    -OutputDir $stageB `
    -CaptureMap (Join-Path $mapDir "capture_map_compact.json") `
    -SequenceId "prose_train_01"

# Stage C: two sequences x two positions, with callback-disabled controls.
& ".\scripts\capture_calibration.ps1" `
    -OutputDir $stageC `
    -CaptureMap (Join-Path $mapDir "capture_map_calibration_full.json") `
    -SequenceIds @("prose_train_01", "structured_val_01") `
    -TokensPerSequence 2

# Stage D: current 16-token screen over all fixed sequences and splits.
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
& ".\scripts\capture_screening.ps1" `
    -OutputDir $stageD `
    -CaptureMap (Join-Path $mapDir "capture_map_compact.json") `
    -TotalCommittedTokens 16 `
    -SequenceIds $screeningSequences
```

The raw wrappers authenticate the exact model and backend, reject unexpected
paths and duplicate capture names, and require zero dropped records. They do
not assemble raw captures into v2 traces.

## 4. Rebuild the current assembled v2 inputs from existing raw captures

The checked-in `config\assembly_contract.json` belongs to the current
capture lineage. Do not reuse it for a new backend or a fresh calibration
whose comparison differs; review and record that capture's contract first.

The following commands rebuild the present compact and calibration v2 inputs
from the already retained raw capture directories, using new output paths:

```powershell
$assemblyStamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")
$contract = (Resolve-Path ".\config\assembly_contract.json").Path

# Calibration parts.
$calibrationSequences = @(
    "prose_train_01",
    "structured_val_01"
)
$calibrationParts = Join-Path $PWD `
    "traces\repro_${assemblyStamp}_v2_calibration_parts"
foreach ($sequence in $calibrationSequences) {
    $raw = Join-Path $PWD `
        "traces\stage_c_calibration_${sequence}_2tok"
    $output = Join-Path $calibrationParts $sequence
    & $py -B -m rankbounds_nvme.cli assemble-raw-trace `
        --raw $raw `
        --output $output `
        --capture-mode calibration_full `
        --contract $contract
    if ($LASTEXITCODE -ne 0) {
        throw "Calibration assembly failed for $sequence"
    }
}

$mergedCalibration = Join-Path $PWD `
    "traces\repro_${assemblyStamp}_v2_calibration_2seq_4tok"
& $py -B -m rankbounds_nvme.trace_merge `
    --manifest (Join-Path $calibrationParts `
        "prose_train_01\manifest.json") `
    --manifest (Join-Path $calibrationParts `
        "structured_val_01\manifest.json") `
    --output $mergedCalibration

# Compact screening parts.
$compactParts = Join-Path $PWD `
    "traces\repro_${assemblyStamp}_v2_screening_parts"
foreach ($sequence in $screeningSequences) {
    $raw = Join-Path $PWD `
        "traces\stage_d_screening_8seq_16tok\$sequence"
    $output = Join-Path $compactParts $sequence
    & $py -B -m rankbounds_nvme.cli assemble-raw-trace `
        --raw $raw `
        --output $output `
        --capture-mode compact `
        --contract $contract
    if ($LASTEXITCODE -ne 0) {
        throw "Compact assembly failed for $sequence"
    }
}

$mergedCompact = Join-Path $PWD `
    "traces\repro_${assemblyStamp}_v2_screening_8seq_16tok"
$mergeArguments = @()
foreach ($sequence in $screeningSequences) {
    $mergeArguments += @(
        "--manifest",
        (Join-Path $compactParts "$sequence\manifest.json")
    )
}
& $py -B -m rankbounds_nvme.trace_merge `
    @mergeArguments `
    --output $mergedCompact
```

Validate the rebuilt manifests:

```powershell
$compactManifest = (Resolve-Path (
    Join-Path $mergedCompact "manifest.json"
)).Path
$calibrationManifest = (Resolve-Path (
    Join-Path $mergedCalibration "manifest.json"
)).Path

& $py -B -m rankbounds_nvme.cli trace-v2-check `
    --manifest $compactManifest `
    --model-sha256 $expectedModelSha

& $py -B -m rankbounds_nvme.cli trace-v2-check `
    --manifest $calibrationManifest `
    --model-sha256 $expectedModelSha
```

To use the retained authenticated inputs instead, set the two variables
explicitly to
`traces\v2_stage_d_screening_8seq_16tok\manifest.json` and
`traces\v2_stage_c_calibration_2seq_4tok\manifest.json`; do not silently
validate one lineage and evaluate another.

## 5. Start the current 16-token sealing screen

The output directory must be new and below `runs`. The command below records
the current default scientific choices explicitly rather than relying on
implicit defaults.

```powershell
$runStamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")
$runDir = Join-Path $PWD "runs\${runStamp}_sealing_screen_16tok"

& ".\scripts\run_sealing_screen.ps1" `
    -Manifest $compactManifest `
    -CalibrationManifest $calibrationManifest `
    -OutputDir $runDir `
    -Ranks @(0, 4, 8, 16, 32, 64) `
    -CoefficientPrecisions @(64, 16) `
    -BasisMethods @(
        "activation_pca",
        "residual_svd",
        "joint_greedy",
        "random_control"
    ) `
    -Codecs @("high2_centered") `
    -TargetDtype "float32" `
    -ResidualBasisSampleRows 64 `
    -WorkingSetGiB 22 `
    -MinimumAvailableGiB 6 `
    -Python $py
```

For a controlled checkpoint test, add `-MaxNewGroups 1`. That limit is
operational only; it is excluded from the scientific fingerprint.

## 6. Resume the same run

Resume only an existing run containing its immutable
`resolved_config.json`:

```powershell
& ".\scripts\resume_sealing_screen.ps1" `
    -OutputDir $runDir `
    -Python $py
```

An optional `-MaxNewGroups N` may again limit the amount of work in one
process. The wrapper reconstructs ranks, precisions, basis methods, codec,
target dtype, sample-row count, model, traces, splits, and memory choices from
the saved configuration.

## 7. Optional larger capture stages

The current evidence is the 16-token screen. Expansion is a separate
scientific decision and requires a new output directory plus an explicit
switch:

```powershell
& ".\scripts\capture_screening.ps1" `
    -OutputDir (Join-Path $PWD `
        "traces\repro_${stamp}_stage_d_64tok") `
    -CaptureMap (Join-Path $mapDir "capture_map_compact.json") `
    -TotalCommittedTokens 64 `
    -SequenceIds $screeningSequences `
    -ExpansionApproved
```

The same rule applies to the supported 256-token stage. Do not relabel the
current 16-token artifacts as a larger stage.

## 8. Verify isolation

```powershell
& ".\scripts\verify_isolation.ps1"
```

This compares the immutable before/after upstream manifests, checks Git paths
outside the experiment, rejects reparse points, and writes the isolation
statement. Header-only tables mean evidence unavailable, not zero.
