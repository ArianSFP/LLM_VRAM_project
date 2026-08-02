[CmdletBinding()]
param(
    [string]$RunId = "combined_cascade"
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Controller = Join-Path $WorkDir "src\operational_control.py"
$CascadeStudy = Join-Path $WorkDir "src\cascade_study.py"
$TaskTemp = Join-Path $WorkDir "tmp\combined_cascade_control"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TaskTemp "pycache"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPATH = Join-Path $WorkDir "src"
$env:TEMP = $TaskTemp
$env:TMP = $TaskTemp
$env:TMPDIR = $TaskTemp

& $Python -B $Controller check-combined --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) {
    throw "Combined cascade prerequisites are incomplete; no run was started."
}
if (-not (Test-Path -LiteralPath $CascadeStudy -PathType Leaf)) {
    throw "Combined cascade prerequisites passed, but src\cascade_study.py is unavailable."
}

& $Python -B $CascadeStudy --work-dir $WorkDir --run-id $RunId
if ($LASTEXITCODE -ne 0) {
    throw "Combined cascade failed with exit code $LASTEXITCODE"
}
