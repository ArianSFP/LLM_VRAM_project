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

Push-Location $WorkDir
try {
    & $Python -B -m pytest --basetemp (Join-Path $WorkDir "tmp\pytest-systems-current") tests\test_row_layout.py tests\test_traffic_accounting.py tests\test_gpu_execution_model.py tests\test_reporting.py
    if ($LASTEXITCODE -ne 0) {
        throw "Systems/accounting tests failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
