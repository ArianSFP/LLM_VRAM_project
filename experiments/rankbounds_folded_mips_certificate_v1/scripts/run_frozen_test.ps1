[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Runner,

    [switch]$UseExistingIsolationAfter
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Program = Join-Path $WorkDir "src\operational_control.py"
$VerifyIsolation = Join-Path $WorkDir "scripts\verify_isolation.ps1"
$ResolvedRunner = (Resolve-Path -LiteralPath $Runner).Path
$TaskTemp = Join-Path $WorkDir "tmp\run_frozen_test"

# Isolation is rechecked immediately before the single opening.  No test path
# is resolved by operational_control.py before this and all frozen bindings pass.
$IsolationArguments = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $VerifyIsolation)
if ($UseExistingIsolationAfter) {
    $IsolationArguments += "-UseExistingAfter"
}
& powershell.exe @IsolationArguments
if ($LASTEXITCODE -ne 0) {
    throw "Pre-test isolation verification failed; test remains closed."
}

New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null
$PriorDontWriteBytecode = $env:PYTHONDONTWRITEBYTECODE
$PriorHashSeed = $env:PYTHONHASHSEED
$PriorTemp = $env:TEMP
$PriorTmp = $env:TMP
$PriorTmpDir = $env:TMPDIR
try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONHASHSEED = "0"
    $env:TEMP = $TaskTemp
    $env:TMP = $TaskTemp
    $env:TMPDIR = $TaskTemp
    & $Python -B $Program run-frozen-test `
        --repo-root $RepoRoot `
        --work-dir $WorkDir `
        --runner $ResolvedRunner
    if ($LASTEXITCODE -ne 0) {
        throw "Frozen test runner failed or was refused with exit code $LASTEXITCODE"
    }
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
    $env:TMPDIR = $PriorTmpDir
}
