[CmdletBinding()]
param(
    [switch]$SkipFullModelHash,
    [switch]$NoWrite
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Program = Join-Path $WorkDir "src\operational_control.py"
$TaskTemp = Join-Path $WorkDir "tmp\verify_inputs"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) {
    throw "Operational control program was not found: $Program"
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
        "-B", $Program, "verify-inputs",
        "--repo-root", $RepoRoot,
        "--work-dir", $WorkDir
    )
    if (-not $SkipFullModelHash) {
        $Arguments += "--full-model-hash"
    }
    if ($NoWrite) {
        $Arguments += "--no-write"
    }
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Input verification failed with exit code $LASTEXITCODE"
    }
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
    $env:TMPDIR = $PriorTmpDir
}
