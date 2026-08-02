$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Pinned repository Python was not found at $Python"
}

& $Python -B (Join-Path $WorkDir "src\reporting.py") --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) {
    throw "Systems/accounting report generation failed with exit code $LASTEXITCODE"
}

