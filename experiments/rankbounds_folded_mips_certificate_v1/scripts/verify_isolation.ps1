[CmdletBinding()]
param(
    [switch]$UseExistingAfter,
    [switch]$NoWrite
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Program = Join-Path $WorkDir "src\operational_control.py"
$Bootstrap = Join-Path $WorkDir "scripts\bootstrap_workspace.ps1"
$TaskTemp = Join-Path $WorkDir "tmp\verify_isolation"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) {
    throw "Operational control program was not found: $Program"
}
if (-not (Test-Path -LiteralPath $Bootstrap -PathType Leaf)) {
    throw "Workspace bootstrap script was not found: $Bootstrap"
}

if (-not $UseExistingAfter) {
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File $Bootstrap -Phase after
    if ($LASTEXITCODE -ne 0) {
        throw "After-manifest capture failed with exit code $LASTEXITCODE"
    }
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
    $Arguments = @(
        "-B", $Program, "verify-isolation",
        "--repo-root", $RepoRoot,
        "--work-dir", $WorkDir
    )
    if ($NoWrite) {
        $Arguments += "--no-write"
    }
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Isolation verification failed with exit code $LASTEXITCODE"
    }
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
    $env:TMPDIR = $PriorTmpDir
}
