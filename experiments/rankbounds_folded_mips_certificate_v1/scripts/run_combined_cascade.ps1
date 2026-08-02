[CmdletBinding()]
param(
    [string]$Python =
        "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$Stage = "run_combined_cascade"
$WorkDir = [System.IO.Path]::GetFullPath(
    (Split-Path -Parent (Split-Path -Parent $PSCommandPath))
)
$SummaryPath = Join-Path $WorkDir "runs\genuine_factor_validation\summary.json"
$DecisionPath = Join-Path $WorkDir "artifacts\stage_decisions\$Stage.json"
$TestFiles = @(
    (Join-Path $WorkDir "tests\test_folded_factorisation.py"),
    (Join-Path $WorkDir "tests\test_residual_bounds.py"),
    (Join-Path $WorkDir "tests\test_sparse_direct_d.py")
)
$script:ControlledTestExitCode = $null
$script:SummarySha256 = $null

function Write-StageDecision {
    param(
        [Parameter(Mandatory = $true)][string]$Status,
        [Parameter(Mandatory = $true)][string]$ReasonCode,
        [Parameter(Mandatory = $true)][string]$Reason,
        [object]$Summary = $null
    )
    $Observed = $null
    if ($null -ne $Summary) {
        $Observed = [ordered]@{
            rank128_conditional_below_50_percent =
                [bool]$Summary.rank128_conditional_below_50_percent
            stop_before_complex_search_indices =
                [bool]$Summary.stop_before_complex_search_indices
            containment_failures = [int]$Summary.containment_failures
            false_certificates = [int]$Summary.false_certificates
            test_positions_opened = [int]$Summary.test_positions_opened
            test_opened = [bool]$Summary.test_opened
        }
    }
    $Record = [ordered]@{
        schema = "rankbounds-folded-mips-stage-decision-v1"
        stage = $Stage
        status = $Status
        reason_code = $ReasonCode
        reason = $Reason
        prerequisite_summary_path = $SummaryPath
        prerequisite_summary_sha256 = $script:SummarySha256
        prerequisite_observations = $Observed
        controlled_tests = [ordered]@{
            paths = @($TestFiles | ForEach-Object {
                $_.Substring($WorkDir.Length + 1)
            })
            exit_code = $script:ControlledTestExitCode
            passed = ($script:ControlledTestExitCode -eq 0)
        }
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
        ($Record | ConvertTo-Json -Depth 10) + [Environment]::NewLine,
        [System.Text.UTF8Encoding]::new($false)
    )
    Move-Item -LiteralPath $Partial -Destination $DecisionPath -Force
    Write-Output ($Record | ConvertTo-Json -Depth 10 -Compress)
}

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
$env:PYTHONHASHSEED = "0"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

$TestArguments = @("-B", "-m", "pytest", "-q", "-p", "no:cacheprovider")
$TestArguments += $TestFiles
& $Python @TestArguments
$script:ControlledTestExitCode = $LASTEXITCODE
if ($script:ControlledTestExitCode -ne 0) {
    Write-StageDecision -Status "not_run" `
        -ReasonCode "controlled_tests_failed" `
        -Reason "Factor, residual, and direct-D cascade tests failed; no genuine cascade was run."
    exit $script:ControlledTestExitCode
}
if (-not (Test-Path -LiteralPath $SummaryPath -PathType Leaf)) {
    Write-StageDecision -Status "not_run" `
        -ReasonCode "missing_genuine_factor_validation_summary" `
        -Reason "The complete genuine factor-validation scan is absent; the combined cascade remains not_run."
    exit 0
}

$script:SummarySha256 = (
    Get-FileHash -LiteralPath $SummaryPath -Algorithm SHA256
).Hash.ToLowerInvariant()
try {
    $Summary = Get-Content -LiteralPath $SummaryPath -Raw -Encoding UTF8 |
        ConvertFrom-Json
    if ([string]$Summary.schema -cne "rankbounds-genuine-factor-validation-v1") {
        throw "Unexpected genuine-factor summary schema."
    }
    if ([bool]$Summary.test_opened -ne $false -or
        [int]$Summary.test_positions_opened -ne 0) {
        throw "The prerequisite summary does not preserve the closed test split."
    }
    if ([int]$Summary.containment_failures -ne 0 -or
        [int]$Summary.false_certificates -ne 0) {
        throw "The prerequisite summary reports a soundness failure."
    }
} catch {
    Write-StageDecision -Status "not_run" `
        -ReasonCode "invalid_genuine_factor_validation_summary" `
        -Reason "Fail-closed prerequisite validation failed: $($_.Exception.Message)"
    exit 2
}

if ([bool]$Summary.stop_before_complex_search_indices -or
    [bool]$Summary.rank128_conditional_below_50_percent) {
    Write-StageDecision -Status "not_run" `
        -ReasonCode "mathematical_stop_rule_rank128_below_50_percent" `
        -Reason "No factorisation reached 50% conditional full-vocabulary certification by rank 128; later cascade stages were stopped and no proof-cascade table was fabricated." `
        -Summary $Summary
    exit 0
}

Write-StageDecision -Status "eligible" `
    -ReasonCode "mathematical_gate_passed" `
    -Reason "Controlled tests and the mathematical geometry gate passed; no unreviewed cascade table was fabricated by this gate wrapper." `
    -Summary $Summary
exit 0
