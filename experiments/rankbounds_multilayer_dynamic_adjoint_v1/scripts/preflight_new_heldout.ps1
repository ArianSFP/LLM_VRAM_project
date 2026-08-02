param(
    [string]$WorkDir = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path -LiteralPath $WorkDir).Path
$RepoDir = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoDir "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned Python missing: $Python"
}
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

& $Python -B (Join-Path $WorkDir "src\heldout_preflight.py") --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) {
    throw "Fresh held-out synthetic preflight failed with exit code $LASTEXITCODE"
}
