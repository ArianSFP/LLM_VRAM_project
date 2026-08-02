<#
.SYNOPSIS
Runs the frozen Grade-A or Grade-B final-down evaluation on the committed
128-position corpus without allowing a test-time configuration change.
#>
[CmdletBinding()]
param(
    [ValidateSet("empirical", "nominal")]
    [string] $Mode = "empirical",

    [ValidateSet("validation", "test")]
    [string] $Split = "validation",

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')]
    [string] $RunId
)

$ErrorActionPreference = "Stop"
$ExpectedFrozenSha256 =
    "53b4f2483d42850bf08bc2558bffa0859be9657a311c1de304595399d0de50d1"
$ExpectedModelSha256 =
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
$workDir = [System.IO.Path]::GetFullPath(
    (Split-Path -Parent $PSScriptRoot)
)
$repository = Split-Path -Parent (Split-Path -Parent $workDir)
$traceSet = Join-Path $workDir "traces\pilot_128_q8_contract_20260730"
$setManifestPath = Join-Path $traceSet "capture_set.json"
$frozenPath = Join-Path $workDir "config\frozen_operating_point.json"
$implementationFreezePath = Join-Path `
    $workDir "config\evaluation_implementation_freeze.json"
$output = Join-Path $workDir "runs\$RunId"

if ((Get-FileHash -LiteralPath $frozenPath -Algorithm SHA256).Hash.ToLowerInvariant() `
        -cne $ExpectedFrozenSha256) {
    throw "Frozen operating-point hash mismatch; test evaluation is forbidden."
}
$frozen = Get-Content -LiteralPath $frozenPath -Raw -Encoding UTF8 |
    ConvertFrom-Json
$Ranks = @($frozen.rank_schedule | ForEach-Object { [int]$_ })
$CompetitorK = [int]$frozen.competitor_k
$ChunkRows = 128
if (($Ranks -join ",") -cne "0,2,4,8,16,32,64" -or
    $CompetitorK -ne 32 -or
    [int]$frozen.coefficient_precision_bits -ne 16 -or
    [string]$frozen.coefficient_precision_kind -cne
        "int16_row_scaled" -or
    [string]$frozen.basis_method -cne "activation_pca" -or
    [string]$frozen.codec -cne "high2_centered" -or
    [string]$frozen.approximation_scope -cne
        "final_selected_expert_down_only") {
    throw "Frozen operating-point fields do not match the reviewed runner."
}

$localPython = Join-Path $workDir ".venv\Scripts\python.exe"
$upstreamPython = Join-Path `
    $repository "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$python = if ($env:RANKBOUNDS_PYTHON) {
    $env:RANKBOUNDS_PYTHON
} elseif (Test-Path -LiteralPath $localPython) {
    $localPython
} elseif (Test-Path -LiteralPath $upstreamPython) {
    $upstreamPython
} else {
    throw "No Python interpreter found. Set RANKBOUNDS_PYTHON."
}
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $workDir "tmp\pycache"
$env:PYTHONPATH = Join-Path $workDir "src"

function Invoke-CaptureSetIntegrity {
    $IntegrityArguments = @(
        (Join-Path $workDir "src\capture_set_integrity.py"),
        "--work-dir", $workDir,
        "--capture-set", $setManifestPath,
        "--expected-status", "complete",
        "--expected-model-sha256", $ExpectedModelSha256,
        "--expected-sequence-count", "16",
        "--expected-positions", "128",
        "--frozen-operating-point", $frozenPath,
        "--expected-frozen-sha256", $ExpectedFrozenSha256
    )
    $IntegrityOutput = @(& $python @IntegrityArguments 2>&1)
    $IntegrityExitCode = $LASTEXITCODE
    if ($IntegrityExitCode -ne 0) {
        throw (
            "Capture-set/frozen-selection integrity failed before use: " +
            ($IntegrityOutput -join [Environment]::NewLine)
        )
    }
    try {
        $Integrity = (
            $IntegrityOutput -join [Environment]::NewLine
        ) | ConvertFrom-Json
    } catch {
        throw "Capture-set integrity helper returned invalid JSON: $_"
    }
    if ([string]$Integrity.status -cne "pass" -or
        [bool]$Integrity.tensor_values_decoded -ne $false -or
        [bool]$Integrity.test_split_analysed -ne $false) {
        throw "Capture-set integrity helper returned an unsafe status."
    }
    return $Integrity
}

function Invoke-ImplementationFreeze {
    $FreezeArguments = @(
        (Join-Path $workDir "src\implementation_freeze.py"),
        "verify",
        "--work-dir", $workDir,
        "--manifest", $implementationFreezePath
    )
    $FreezeOutput = @(& $python @FreezeArguments 2>&1)
    $FreezeExitCode = $LASTEXITCODE
    if ($FreezeExitCode -ne 0) {
        throw (
            "Evaluation implementation freeze verification failed: " +
            ($FreezeOutput -join [Environment]::NewLine)
        )
    }
    try {
        $Freeze = ($FreezeOutput -join [Environment]::NewLine) |
            ConvertFrom-Json
    } catch {
        throw "Implementation-freeze helper returned invalid JSON: $_"
    }
    if ([string]$Freeze.status -cne "pass") {
        throw "Implementation-freeze helper returned an unsafe status."
    }
    return $Freeze
}

if (-not (Test-Path -LiteralPath $setManifestPath -PathType Leaf)) {
    throw "Complete Corpus128 manifest is absent: $setManifestPath"
}
$PreflightImplementation = Invoke-ImplementationFreeze
$PreflightIntegrity = Invoke-CaptureSetIntegrity
$set = Get-Content -LiteralPath $setManifestPath -Raw -Encoding UTF8 |
    ConvertFrom-Json
if ([string]$set.run_status -cne "complete" -or
    [int]$set.committed_positions_observed -ne 128 -or
    [int]$set.sequence_count_target -ne 16 -or
    [string]$set.model_sha256 -cne $ExpectedModelSha256 -or
    $set.whole_sequence_split_isolation -ne $true) {
    throw "Corpus128 manifest is incomplete or violates its frozen contract."
}

$trainingParts = @(
    $set.immutable_parts |
        Where-Object { [string]$_.split -ceq "train" } |
        Sort-Object sequence_id |
        ForEach-Object {
            [System.IO.Path]::GetFullPath([string]$_.part_directory)
        }
)
$evaluationParts = @(
    $set.immutable_parts |
        Where-Object { [string]$_.split -ceq $Split } |
        Sort-Object sequence_id |
        ForEach-Object {
            [System.IO.Path]::GetFullPath([string]$_.part_directory)
        }
)
if ($trainingParts.Count -ne 8 -or $evaluationParts.Count -ne 4) {
    throw (
        "Expected eight training and four $Split immutable trace parts; got " +
        "$($trainingParts.Count) and $($evaluationParts.Count)."
    )
}
foreach ($part in @($trainingParts + $evaluationParts)) {
    if (-not (Test-Path -LiteralPath $part -PathType Container)) {
        throw "Immutable trace part is absent: $part"
    }
}
$PreflightValidationRecords = @()
if ($Split -ceq "test") {
    foreach ($CandidateRecord in @(
        Get-ChildItem -LiteralPath (Join-Path $workDir "runs") `
            -Filter "frozen_selection_provenance.json" -File -Recurse `
            -ErrorAction SilentlyContinue
    )) {
        $Candidate = Get-Content -LiteralPath $CandidateRecord.FullName `
            -Raw -Encoding UTF8 | ConvertFrom-Json
        if ([string]$Candidate.split -ceq "validation" -and
            [string]$Candidate.mode -ceq $Mode -and
            [string]$Candidate.frozen_operating_point_sha256 -ceq
                $ExpectedFrozenSha256 -and
            [string]$Candidate.capture_set_manifest_sha256 -ceq
                [string]$PreflightIntegrity.capture_set_sha256 -and
            [string]$Candidate.implementation_freeze_sha256 -ceq
                [string]$PreflightImplementation.manifest_sha256) {
            $PreflightValidationRecords += [ordered]@{
                path = $CandidateRecord.FullName
                sha256 = (
                    Get-FileHash -LiteralPath $CandidateRecord.FullName `
                        -Algorithm SHA256
                ).Hash.ToLowerInvariant()
            }
        }
    }
    if ($PreflightValidationRecords.Count -ne 1) {
        throw (
            "Test analysis requires exactly one authenticated comparable " +
            "main validation run; found $($PreflightValidationRecords.Count)."
        )
    }
}
if (Test-Path -LiteralPath $output) {
    throw "Immutable output run already exists: $output"
}

$arguments = @(
    "-m", "token_certification.cli", $Mode,
    "--output", $output,
    "--run-id", $RunId,
    "--split", $Split,
    "--basis-method", "activation_pca",
    "--codec", "high2_centered",
    "--coefficient-precision", "16",
    "--competitor-k", [string]$CompetitorK,
    "--chunk-rows", [string]$ChunkRows,
    "--ranks"
)
$arguments += @($Ranks | ForEach-Object { [string]$_ })
foreach ($part in $trainingParts) {
    $arguments += @("--train-trace", $part)
}
foreach ($part in $evaluationParts) {
    $arguments += @("--eval-trace", $part)
}

& $python @arguments
$stageExitCode = $LASTEXITCODE
if ($stageExitCode -eq 0) {
    $PostflightIntegrity = Invoke-CaptureSetIntegrity
    $PostflightImplementation = Invoke-ImplementationFreeze
    $PreFrozenIntegritySha = [string](
        $PreflightIntegrity.frozen_selection_integrity.frozen_operating_point_sha256
    )
    $PostFrozenIntegritySha = [string](
        $PostflightIntegrity.frozen_selection_integrity.frozen_operating_point_sha256
    )
    if ([string]$PostflightIntegrity.capture_set_sha256 -cne
        [string]$PreflightIntegrity.capture_set_sha256 -or
        [string]$PostflightIntegrity.authenticated_manifest_chain_sha256 -cne
        [string]$PreflightIntegrity.authenticated_manifest_chain_sha256 -or
        $PostFrozenIntegritySha -cne $PreFrozenIntegritySha) {
        throw (
            "Frozen input evidence changed during evaluation; output is not " +
            "eligible for reporting."
        )
    }
    if ([string]$PostflightImplementation.manifest_sha256 -cne
        [string]$PreflightImplementation.manifest_sha256 -or
        [string]$PostflightImplementation.code_tree_sha256 -cne
        [string]$PreflightImplementation.code_tree_sha256 -or
        [string]$PostflightImplementation.python_executable_sha256 -cne
        [string]$PreflightImplementation.python_executable_sha256 -or
        [string]$PostflightImplementation.numpy_tree_sha256 -cne
        [string]$PreflightImplementation.numpy_tree_sha256) {
        throw (
            "Evaluation implementation or runtime changed during evaluation; " +
            "output is not eligible for reporting."
        )
    }
    $BasisTrainingPath = Join-Path $output "basis_training.json"
    if (-not (Test-Path -LiteralPath $BasisTrainingPath -PathType Leaf)) {
        throw "Completed evaluation did not write basis_training.json."
    }
    $BasisTraining = Get-Content -LiteralPath $BasisTrainingPath -Raw `
        -Encoding UTF8 | ConvertFrom-Json
    $BasisTrainingSha256 = (
        Get-FileHash -LiteralPath $BasisTrainingPath -Algorithm SHA256
    ).Hash.ToLowerInvariant()
    $InternalBasisSha256 = [string]$BasisTraining.basis_sha256
    if ($InternalBasisSha256 -cnotmatch '^[0-9a-f]{64}$' -or
        [string]$BasisTraining.method -cne "activation_pca" -or
        [int]$BasisTraining.training_samples -le 0) {
        throw "basis_training.json has an invalid identity or sample count."
    }
    $ExpectedTrainingSequences = @(
        $set.immutable_parts |
            Where-Object { [string]$_.split -ceq "train" } |
            Select-Object -ExpandProperty sequence_id -Unique |
            Sort-Object
    )
    $ObservedTrainingSequences = @(
        $BasisTraining.training_sequences | ForEach-Object { [string]$_ } |
            Sort-Object
    )
    if (($ExpectedTrainingSequences -join "`n") -cne
        ($ObservedTrainingSequences -join "`n")) {
        throw "The evaluated basis was not trained on exactly the frozen train split."
    }
    $ComparableValidationRecords = @()
    if ($Split -ceq "test") {
        foreach ($CandidateRecord in @(
            Get-ChildItem -LiteralPath (Join-Path $workDir "runs") `
                -Filter "frozen_selection_provenance.json" -File -Recurse `
                -ErrorAction SilentlyContinue
        )) {
            try {
                $Candidate = Get-Content -LiteralPath $CandidateRecord.FullName `
                    -Raw -Encoding UTF8 | ConvertFrom-Json
                if ([string]$Candidate.split -ceq "validation" -and
                    [string]$Candidate.mode -ceq $Mode -and
                    [string]$Candidate.frozen_operating_point_sha256 -ceq
                        $ExpectedFrozenSha256 -and
                    [string]$Candidate.capture_set_manifest_sha256 -ceq
                        [string]$PreflightIntegrity.capture_set_sha256 -and
                    [string]$Candidate.implementation_freeze_sha256 -ceq
                        [string]$PreflightImplementation.manifest_sha256) {
                    if ([string]$Candidate.basis_sha256 -cne
                        $InternalBasisSha256 -or
                        [string]$Candidate.basis_training_file_sha256 -cne
                        $BasisTrainingSha256) {
                        throw (
                            "Test basis differs from comparable frozen validation " +
                            "run: $($CandidateRecord.FullName)"
                        )
                    }
                    $ComparableValidationRecords += [ordered]@{
                        path = $CandidateRecord.FullName
                        sha256 = (
                            Get-FileHash -LiteralPath $CandidateRecord.FullName `
                                -Algorithm SHA256
                        ).Hash.ToLowerInvariant()
                    }
                }
            } catch {
                throw (
                    "Could not authenticate comparable validation provenance " +
                    "$($CandidateRecord.FullName): $_"
                )
            }
        }
        if ($ComparableValidationRecords.Count -ne 1 -or
            [string]$ComparableValidationRecords[0].path -cne
                [string]$PreflightValidationRecords[0].path -or
            [string]$ComparableValidationRecords[0].sha256 -cne
                [string]$PreflightValidationRecords[0].sha256) {
            throw (
                "Comparable validation provenance changed or became " +
                "ambiguous during test evaluation."
            )
        }
    }
    $selectionRecord = [ordered]@{
        schema = "rankbounds-token-certification-frozen-selection-link-v1"
        run_id = $RunId
        split = $Split
        mode = $Mode
        frozen_operating_point_path = $frozenPath
        frozen_operating_point_sha256 = $ExpectedFrozenSha256
        capture_set_manifest_path = $setManifestPath
        capture_set_manifest_sha256 = (
            Get-FileHash -LiteralPath $setManifestPath -Algorithm SHA256
        ).Hash.ToLowerInvariant()
        capture_set_integrity_schema = [string]$PreflightIntegrity.schema
        authenticated_manifest_chain_sha256 = [string]$PreflightIntegrity.
            authenticated_manifest_chain_sha256
        authenticated_label_files_per_part = @(
            $PreflightIntegrity.authenticated_label_files_per_part
        )
        frozen_selection_evidence_integrity = $PreflightIntegrity.
            frozen_selection_integrity
        integrity_revalidated_after_evaluation = $true
        implementation_freeze_path = $implementationFreezePath
        implementation_freeze_sha256 = [string]$PreflightImplementation.manifest_sha256
        evaluation_code_tree_sha256 = [string]$PreflightImplementation.code_tree_sha256
        python_executable_sha256 = [string]$PreflightImplementation.python_executable_sha256
        numpy_version = [string]$PreflightImplementation.numpy_version
        numpy_tree_sha256 = [string]$PreflightImplementation.numpy_tree_sha256
        implementation_revalidated_after_evaluation = $true
        basis_training_path = $BasisTrainingPath
        basis_training_file_sha256 = $BasisTrainingSha256
        basis_sha256 = $InternalBasisSha256
        basis_training_sequences = $ObservedTrainingSequences
        basis_training_samples = [int]$BasisTraining.training_samples
        comparable_validation_basis_records = $ComparableValidationRecords
        comparable_validation_basis_record_count =
            $ComparableValidationRecords.Count
        training_sequence_count = $trainingParts.Count
        evaluation_sequence_count = $evaluationParts.Count
        actual_rank_schedule = $Ranks
        actual_competitor_k = $CompetitorK
        actual_coefficient_precision_bits = 16
        actual_coefficient_precision_kind = "int16_row_scaled"
        actual_basis_method = "activation_pca"
        actual_codec = "high2_centered"
        actual_chunk_rows = $ChunkRows
        test_configuration_changed = $false
    }
    $selectionPath = Join-Path $output "frozen_selection_provenance.json"
    $partial = "$selectionPath.partial"
    [System.IO.File]::WriteAllText(
        $partial,
        ($selectionRecord | ConvertTo-Json -Depth 16) + [Environment]::NewLine,
        [System.Text.UTF8Encoding]::new($false)
    )
    [System.IO.File]::Move($partial, $selectionPath)
}
exit $stageExitCode
