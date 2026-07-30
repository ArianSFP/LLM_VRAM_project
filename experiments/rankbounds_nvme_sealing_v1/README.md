# Rank-Bounds NVMe Sealing v1

This is an isolated, low-memory experiment for the exact local
`Qwen3.6-35B-A3B-Q8_0.gguf`. It tests whether cumulative low-rank residual
corrections, sound Cauchy-Schwarz intervals, and exact unresolved-row fallback
can reduce routed-expert residual traffic.

The authoritative GGUF remains outside this directory and is opened read-only.
All editable source, builds, traces, artifacts, temporary files, and run
outputs stay below this experiment directory.

## Current evidence boundary

- The model is the 34.368728-GiB Q8_0 GGUF with SHA-256
  `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`.
- Synthetic activations are restricted to tests and are not Qwen efficacy
  evidence.
- Real-weight reconstruction is mathematical-reference evidence.
- The current genuine compact screening trace contains 16 committed tokens
  across eight whole sequences, all 40 layers, and all eight selected experts.
- The current calibration trace contains four committed tokens across two
  sequences and retains captured projection/reference tensors.
- Results produced on this machine are, at most,
  `genuine_activation_nvme_screening`; they are not production-backend timing
  or throughput validation.
- The callback trace build is never used for production timing claims.
- Expansion to 64 or 256 committed tokens is optional and gated. It is not
  part of the current 16-token evidence.

## Layout

- `baseline_snapshot/`: immutable copy of the supplied upstream pack.
- `src/rankbounds_nvme/`: editable Python implementation.
- `src/llama_ranktrace/`: trace-only C++ backend.
- `vendor/llama.cpp/`: checkout pinned to
  `0e4a0362239713ea95a6864a17a8de4b0ad90d62`.
- `patches/`: reproducible llama.cpp integration patch.
- `build/llama-ranktrace/`: isolated CPU-only build.
- `config/`: model, capture-map, graph-semantic, and assembly contracts.
- `corpus/`: fixed whole-sequence screening corpus and splits.
- `traces/`: immutable raw captures and assembled v2 traces.
- `artifacts/`: model inspection and reusable non-run artifacts.
- `runs/`: immutable or resumable run directories.
- `tmp/`: experiment-scoped temporary files and caches.
- `provenance/`: model, environment, and isolation manifests.

## PowerShell setup

Run from PowerShell. The explicit bundled Python is preferred; the code below
falls back to a local virtual environment and then a Python executable on
`PATH`.

```powershell
$work = "C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_nvme_sealing_v1"
$model = "C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf"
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
                throw "Python was not found."
            }
            $py = $pythonCommand.Source
        }
    }
}

$env:PYTHONPATH = (Join-Path $PWD "src")
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:TEMP = (Join-Path $PWD "tmp")
$env:TMP = $env:TEMP

& ".\scripts\bootstrap_workspace.ps1" -RunTests -Python $py
& $py -B -m rankbounds_nvme.cli inspect-model --model $model
& ".\scripts\build_trace_backend.ps1"
```

## Exact Stage A-D capture commands

Capture outputs are immutable. The following commands deliberately use a new
UTC-stamped path. Stage A generates capture maps tied to that exact
enumeration. Inspect the generated graph approval and capture maps before
continuing.

```powershell
$stamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")
$stageA = Join-Path $PWD "traces\repro_${stamp}_stage_a_enumeration"
$mapDir = Join-Path $PWD "artifacts\repro_${stamp}_capture_maps"
$stageB = Join-Path $PWD "traces\repro_${stamp}_stage_b_smoke"
$stageC = Join-Path $PWD "traces\repro_${stamp}_stage_c_calibration"
$stageD = Join-Path $PWD "traces\repro_${stamp}_stage_d_16tok"

# Stage A: enumerate one committed token without copying graph tensors.
& ".\scripts\enumerate_graph.ps1" `
    -OutputDir $stageA `
    -SequenceId "prose_train_01"

& $py -B -m rankbounds_nvme.graph_semantics `
    --enumeration $stageA `
    --output $mapDir

# Review these before capture:
#   $mapDir\graph_semantic_approval.json
#   $mapDir\capture_map_compact.json
#   $mapDir\capture_map_calibration_full.json

# Stage B: one-token compact smoke capture.
& ".\scripts\capture_smoke.ps1" `
    -OutputDir $stageB `
    -CaptureMap (Join-Path $mapDir "capture_map_compact.json") `
    -SequenceId "prose_train_01"

# Stage C: four calibration_full positions and callback-disabled controls.
& ".\scripts\capture_calibration.ps1" `
    -OutputDir $stageC `
    -CaptureMap (Join-Path $mapDir "capture_map_calibration_full.json") `
    -SequenceIds @("prose_train_01", "structured_val_01") `
    -TokensPerSequence 2

# Stage D: current eight-sequence, 16-token compact screening stage.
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

These scripts create authenticated raw captures. They do not silently replace
or overwrite the checked-in assembled v2 traces. See `REPRODUCE.md` for raw
assembly and merge commands.

## Current 16-token sealing and resume commands

The sealing wrapper requires both manifests and a new output directory. The
following command uses the current authenticated screening and calibration
manifests. It records the current default rank, precision, basis, codec,
target-dtype, sampling, and memory choices explicitly.

Validation evaluates the declared method/precision/rank grid and commits one
operating point before any test occurrence is opened. The held-out pass then
keeps the validation-selected codec and basis fixed while evaluating ranks
0, 4, 8, 16, 32, and 64 at both the selected coefficient precision and the
exact-float64 research control. That post-selection curve is diagnostic—it is
not used to reselect the operating point. For every unresolved held-out row it
records the exact interval-endpoint protrusion beyond the authoritative target
rounding cell, normalized by local ULP and cell width, and separately flags
centres that cannot be repaired by radius shrink alone.

```powershell
$compactManifest = (Resolve-Path `
    ".\traces\v2_stage_d_screening_8seq_16tok\manifest.json").Path
$calibrationManifest = (Resolve-Path `
    ".\traces\v2_stage_c_calibration_2seq_4tok\manifest.json").Path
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

If the run stops at an atomic group boundary, resume the same scientific
configuration from `resolved_config.json`:

```powershell
& ".\scripts\resume_sealing_screen.ps1" `
    -OutputDir $runDir `
    -Python $py
```

`-MaxNewGroups` may be supplied to either wrapper as an operational
checkpoint limit. It does not change the scientific fingerprint. Do not use
the resume wrapper with a different run directory or changed scientific
choices.

## Optional expansion and isolation

Only after an explicit scientific decision to expand may Stage D be repeated
at 64 or 256 committed tokens, using a new output directory and
`-ExpansionApproved`. The current evidence remains the 16-token screen.

At the end of the work session:

```powershell
& ".\scripts\verify_isolation.ps1"
```

Header-only CSV files mean that evidence was unavailable; they do not encode
zero-valued measurements.
