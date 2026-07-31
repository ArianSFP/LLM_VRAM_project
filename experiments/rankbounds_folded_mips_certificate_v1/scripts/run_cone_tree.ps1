[CmdletBinding()]
param(
    [string]$Python =
        "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$Stage = "run_cone_tree"
$Method = "cone_tree"
$WorkDir = [System.IO.Path]::GetFullPath(
    (Split-Path -Parent (Split-Path -Parent $PSCommandPath))
)
$SummaryPath = Join-Path $WorkDir "runs\genuine_factor_validation\summary.json"
$DecisionPath = Join-Path $WorkDir "artifacts\stage_decisions\$Stage.json"
$TestFiles = @((Join-Path $WorkDir "tests\test_exact_search.py"))
$script:ControlledTestExitCode = $null
$script:SummarySha256 = $null

function Get-OptionalProperty {
    param([object]$Object, [string]$Name)
    if ($null -eq $Object) {
        return $null
    }
    $Property = $Object.PSObject.Properties[$Name]
    if ($null -eq $Property) {
        return $null
    }
    return $Property.Value
}

function Get-GateObservations {
    param([object]$Summary)
    if ($null -eq $Summary) {
        return $null
    }
    $Best = Get-OptionalProperty $Summary "best_operating_point"
    $ExplicitGate = Get-OptionalProperty `
        $Summary "deployable_sequential_geometry_gate"
    return [ordered]@{
        residual_bound_scope =
            [string](Get-OptionalProperty $Summary "residual_bound_scope")
        best_bound_family =
            [string](Get-OptionalProperty $Best "bound_family")
        best_factorisation =
            [string](Get-OptionalProperty $Best "factorisation")
        best_rank = Get-OptionalProperty $Best "rank"
        best_search_method =
            [string](Get-OptionalProperty $Best "search_method")
        best_full_vocabulary_status =
            [string](Get-OptionalProperty $Best "full_vocabulary_status")
        explicit_deployable_sequential_geometry_gate = $ExplicitGate
        containment_failures =
            Get-OptionalProperty $Summary "containment_failures"
        false_certificates =
            Get-OptionalProperty $Summary "false_certificates"
        test_opened = Get-OptionalProperty $Summary "test_opened"
        test_positions_opened =
            Get-OptionalProperty $Summary "test_positions_opened"
    }
}

function Write-StageDecision {
    param(
        [Parameter(Mandatory = $true)][string]$Status,
        [Parameter(Mandatory = $true)][string]$ReasonCode,
        [Parameter(Mandatory = $true)][string]$Reason,
        [object]$Summary = $null
    )
    $Record = [ordered]@{
        schema = "rankbounds-folded-mips-stage-decision-v1"
        stage = $Stage
        method = $Method
        status = $Status
        reason_code = $ReasonCode
        reason = $Reason
        prerequisite_summary_path = $SummaryPath
        prerequisite_summary_sha256 = $script:SummarySha256
        prerequisite_observations = Get-GateObservations $Summary
        controlled_tests = [ordered]@{
            paths = @($TestFiles | ForEach-Object {
                $_.Substring($WorkDir.Length + 1)
            })
            exit_code = $script:ControlledTestExitCode
            passed = ($script:ControlledTestExitCode -eq 0)
        }
        genuine_index_executed = $false
        metrics_written = $false
        evidence_grade = "not_applicable_stage_decision"
        full_vocabulary_status = "not_run"
        tables_written = @()
        test_opened = $false
        created_utc = [DateTime]::UtcNow.ToString("o")
    }
    $Directory = Split-Path -Parent $DecisionPath
    New-Item -ItemType Directory -Force -Path $Directory | Out-Null
    $Partial = "$DecisionPath.partial"
    [System.IO.File]::WriteAllText(
        $Partial,
        ($Record | ConvertTo-Json -Depth 12) + [Environment]::NewLine,
        [System.Text.UTF8Encoding]::new($false)
    )
    Move-Item -LiteralPath $Partial -Destination $DecisionPath -Force
    Write-Output ($Record | ConvertTo-Json -Depth 12 -Compress)
}

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
$env:PYTHONHASHSEED = "0"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

$TestArguments = @("-B", "-m", "pytest", "-q", "-p", "no:cacheprovider")
$TestArguments += $TestFiles
& $Python @TestArguments
$script:ControlledTestExitCode = $LASTEXITCODE
if ($script:ControlledTestExitCode -ne 0) {
    Write-StageDecision `
        -Status "not_run" `
        -ReasonCode "controlled_tests_failed" `
        -Reason "Exact-search controlled tests failed; no genuine cone tree was run."
    exit $script:ControlledTestExitCode
}

if (-not (Test-Path -LiteralPath $SummaryPath -PathType Leaf)) {
    Write-StageDecision `
        -Status "not_run" `
        -ReasonCode "missing_genuine_factor_validation_summary" `
        -Reason "The genuine sequential-scan summary is absent; no cone tree was run."
    exit 0
}

$script:SummarySha256 = (
    Get-FileHash -LiteralPath $SummaryPath -Algorithm SHA256
).Hash.ToLowerInvariant()
try {
    $Summary = Get-Content -LiteralPath $SummaryPath -Raw -Encoding UTF8 |
        ConvertFrom-Json
    if ([string](Get-OptionalProperty $Summary "schema") -cne
        "rankbounds-genuine-factor-validation-v1") {
        throw "Unexpected genuine-factor summary schema."
    }
    $Best = Get-OptionalProperty $Summary "best_operating_point"
    if ($null -eq $Best) {
        throw "The summary has no best_operating_point."
    }
    if ([bool](Get-OptionalProperty $Summary "test_opened") -ne $false -or
        [int](Get-OptionalProperty $Summary "test_positions_opened") -ne 0) {
        throw "The prerequisite summary does not preserve the closed test split."
    }
    if ([int](Get-OptionalProperty $Summary "containment_failures") -ne 0 -or
        [int](Get-OptionalProperty $Summary "false_certificates") -ne 0) {
        throw "The prerequisite summary reports a soundness failure."
    }
} catch {
    Write-StageDecision `
        -Status "not_run" `
        -ReasonCode "invalid_genuine_factor_validation_summary" `
        -Reason "Fail-closed prerequisite validation failed: $($_.Exception.Message)"
    exit 2
}

$Scope = [string](Get-OptionalProperty $Summary "residual_bound_scope")
$BoundFamily = [string](Get-OptionalProperty $Best "bound_family")
$OracleOnly = (
    $Scope -match "(?i)activation[-_ ]contracted|oracle|not deployable" -or
    $BoundFamily -match "(?i)activation[-_ ]contracted|oracle"
)
if ($OracleOnly) {
    Write-StageDecision `
        -Status "not_run" `
        -ReasonCode "activation_contracted_oracle_is_not_deployable_geometry" `
        -Reason "The sequential result uses an activation-contracted residual oracle. It is a scientific scan baseline, not deployable joint-factor cone-tree geometry." `
        -Summary $Summary
    exit 0
}

$ExplicitGate = Get-OptionalProperty `
    $Summary "deployable_sequential_geometry_gate"
if ($ExplicitGate -isnot [bool] -or -not [bool]$ExplicitGate) {
    Write-StageDecision `
        -Status "not_run" `
        -ReasonCode "no_explicit_deployable_sequential_geometry_gate" `
        -Reason "No authenticated summary field explicitly passes a deployable sequential geometry gate; no genuine cone tree was run." `
        -Summary $Summary
    exit 0
}

$Factorisation = [string](Get-OptionalProperty $Best "factorisation")
$Rank = [int](Get-OptionalProperty $Best "rank")
if ($Factorisation -notmatch "(?i)^joint" -or $Rank -le 0) {
    Write-StageDecision `
        -Status "not_run" `
        -ReasonCode "joint_low_dimensional_geometry_not_selected" `
        -Reason "Cone-tree search requires an explicitly selected positive-rank joint full-score geometry; the authenticated operating point does not provide one." `
        -Summary $Summary
    exit 0
}

Write-StageDecision `
    -Status "eligible" `
    -ReasonCode "deployable_joint_geometry_gate_passed" `
    -Reason "The controlled tests and explicit deployable joint sequential geometry gate passed. Genuine execution requires authenticated method-specific factor and cone-node artifacts; this wrapper wrote no metrics." `
    -Summary $Summary
exit 0
