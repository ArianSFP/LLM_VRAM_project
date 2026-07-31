[CmdletBinding()]
param(
    [string]$InputRunId = "dual_pilot_k8",
    [string]$OutputRunId = "progressive_dual"
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Controller = Join-Path $WorkDir "src\operational_control.py"
$TaskTemp = Join-Path $WorkDir "tmp\progressive_dual_control"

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

& $Python -B $Controller progressive-extract `
    --work-dir $WorkDir `
    --input-run-id $InputRunId `
    --output-run-id $OutputRunId
if ($LASTEXITCODE -ne 0) {
    throw "Progressive-dual extraction refused with exit code $LASTEXITCODE"
}
