[CmdletBinding()]
param(
    [switch]$NoWrite
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Program = Join-Path $WorkDir "src\operational_control.py"
$TaskTemp = Join-Path $WorkDir "tmp\resume_experiment"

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
        "-B", $Program, "resume",
        "--repo-root", $RepoRoot,
        "--work-dir", $WorkDir
    )
    if ($NoWrite) {
        $Arguments += "--no-write"
    }
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Resume-state verification failed with exit code $LASTEXITCODE"
    }
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
    $env:TMPDIR = $PriorTmpDir
}
