[CmdletBinding()]
param(
    [switch]$SkipControlledTests
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Guard = Join-Path $WorkDir "src\combined_cascade.py"
$ValidationRunId = "validation"
$CascadeRunId = "validation_survivor_direct_d"
$TopTwoRunId = "multi_candidate"
$OutputRunId = "combined_cascade"
$TaskTemp = Join-Path $WorkDir "tmp\combined_cascade"
$Pycache = Join-Path $WorkDir "tmp\pycache"
$PytestTemp = Join-Path $WorkDir "tmp\pytest_combined_cascade"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
if (-not (Test-Path -LiteralPath $Guard -PathType Leaf)) {
    throw "Combined-cascade authentication guard was not found: $Guard"
}
New-Item -ItemType Directory -Force -Path $TaskTemp, $Pycache | Out-Null

$PriorDontWriteBytecode = $env:PYTHONDONTWRITEBYTECODE
$PriorPycachePrefix = $env:PYTHONPYCACHEPREFIX
$PriorHashSeed = $env:PYTHONHASHSEED
$PriorTemp = $env:TEMP
$PriorTmp = $env:TMP
$PriorTmpDir = $env:TMPDIR

function Invoke-Guard {
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [string]$RequiredStage = "closed",
        [string]$StatusValue = "in_progress",
        [string]$Message = ""
    )
    $Arguments = @(
        "-B", $Guard, $Command,
        "--work-dir", $WorkDir,
        "--validation-run-id", $ValidationRunId,
        "--cascade-run-id", $CascadeRunId,
        "--top-two-run-id", $TopTwoRunId,
        "--output-run-id", $OutputRunId
    )
    if ($Command -eq "require") { $Arguments += @("--stage", $RequiredStage) }
    if ($Command -eq "record") {
        $Arguments += @("--stage", $RequiredStage, "--status-value", $StatusValue, "--message", $Message)
    }
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Combined-cascade guard failed: command=$Command stage=$RequiredStage"
    }
}

function Get-RunPresence {
    param([Parameter(Mandatory = $true)][string]$RunId)
    $RunDir = Join-Path $WorkDir ("runs\{0}" -f $RunId)
    $Completion = Join-Path $RunDir "checkpoints\run_complete.json"
    if (Test-Path -LiteralPath $Completion -PathType Leaf) { return "completion_present" }
    if (Test-Path -LiteralPath $RunDir -PathType Container) {
        $Any = Get-ChildItem -LiteralPath $RunDir -Force -ErrorAction Stop | Select-Object -First 1
        if ($null -ne $Any) { return "partial_or_in_progress" }
    }
    return "absent"
}

try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONPYCACHEPREFIX = $Pycache
    $env:PYTHONHASHSEED = "0"
    $env:TEMP = $TaskTemp
    $env:TMP = $TaskTemp
    $env:TMPDIR = $TaskTemp
    $env:PYTHONPATH = Join-Path $WorkDir "src"
    $env:OMP_NUM_THREADS = "1"
    $env:OPENBLAS_NUM_THREADS = "1"
    $env:MKL_NUM_THREADS = "1"

    Invoke-Guard -Command "record" -RequiredStage "preflight" -StatusValue "in_progress" -Message "combined cascade preflight started"
    Invoke-Guard -Command "require" -RequiredStage "closed"

    & (Join-Path $WorkDir "scripts\verify_isolation.ps1") -AllowMissingAfter -NoWrite
    if ($LASTEXITCODE -ne 0) { throw "Pre-cascade isolation audit failed" }

    if (-not $SkipControlledTests) {
        & $Python -B -m pytest -p no:cacheprovider --basetemp $PytestTemp -q (Join-Path $WorkDir "tests")
        if ($LASTEXITCODE -ne 0) { throw "Controlled tests failed before combined cascade" }
    }

    $ValidationPresence = Get-RunPresence -RunId $ValidationRunId
    if ($ValidationPresence -eq "partial_or_in_progress") {
        throw "Validation is partial or currently owned by another process; refusing duplicate launch"
    }
    if ($ValidationPresence -eq "absent") {
        Invoke-Guard -Command "record" -RequiredStage "validation" -StatusValue "in_progress" -Message "launching full validation"
        & (Join-Path $WorkDir "scripts\run_full_vocabulary_bounds.ps1")
        if ($LASTEXITCODE -ne 0) { throw "Full validation stage failed" }
    }
    Invoke-Guard -Command "require" -RequiredStage "validation"
    Invoke-Guard -Command "require" -RequiredStage "closed"

    $CascadePresence = Get-RunPresence -RunId $CascadeRunId
    if ($CascadePresence -eq "partial_or_in_progress") {
        throw "Survivor cascade is partial or currently owned by another process; refusing overwrite"
    }
    if ($CascadePresence -eq "absent") {
        Invoke-Guard -Command "record" -RequiredStage "survivor_cascade" -StatusValue "in_progress" -Message "launching signed direct-D survivor cascade"
        & $Python -B (Join-Path $WorkDir "src\genuine_survivor_cascade.py") `
            --work-dir $WorkDir `
            --coarse-run-id $ValidationRunId `
            --output-run-id $CascadeRunId `
            --sparse-counts "4,8,16,32" `
            --diagnostic-sparse-counts "64,128,256,512"
        if ($LASTEXITCODE -ne 0) { throw "Signed survivor direct-D stage failed" }
    }
    Invoke-Guard -Command "require" -RequiredStage "cascade"
    Invoke-Guard -Command "require" -RequiredStage "closed"

    $TopTwoPresence = Get-RunPresence -RunId $TopTwoRunId
    if ($TopTwoPresence -eq "partial_or_in_progress") {
        throw "Top-two run is partial or currently owned by another process; refusing overwrite"
    }
    if ($TopTwoPresence -eq "absent") {
        Invoke-Guard -Command "record" -RequiredStage "top_two" -StatusValue "in_progress" -Message "launching runtime-observable top-two proof"
        & (Join-Path $WorkDir "scripts\run_multi_candidate.ps1") `
            -CoarseRunId $ValidationRunId `
            -CascadeRunId $CascadeRunId `
            -OutputRunId $TopTwoRunId `
            -ChunkRows 1024
        if ($LASTEXITCODE -ne 0) { throw "Top-two stage failed" }
    }
    Invoke-Guard -Command "require" -RequiredStage "top_two"
    Invoke-Guard -Command "require" -RequiredStage "closed"

    & (Join-Path $WorkDir "scripts\verify_isolation.ps1") -AllowMissingAfter -NoWrite
    if ($LASTEXITCODE -ne 0) { throw "Post-cascade isolation audit failed" }
    Invoke-Guard -Command "finalize"
}
catch {
    try {
        Invoke-Guard -Command "record" -RequiredStage "blocked" -StatusValue "blocked" -Message $_.Exception.Message
    }
    catch {
        Write-Warning "Could not persist combined-cascade blocked decision: $($_.Exception.Message)"
    }
    throw
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONPYCACHEPREFIX = $PriorPycachePrefix
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
    $env:TMPDIR = $PriorTmpDir
}
