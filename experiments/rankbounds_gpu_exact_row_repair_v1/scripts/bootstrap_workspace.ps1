$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"
$Python = Join-Path (Split-Path -Parent (Split-Path -Parent $WorkDir)) "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Pinned repository Python was not found at $Python"
}

$Directories = @(
    "config", "provenance", "src", "tests", "scripts", "traces",
    "databases", "artifacts", "runs", "plots", "build", "tmp", "vendor"
)
foreach ($Directory in $Directories) {
    New-Item -ItemType Directory -Force -Path (Join-Path $WorkDir $Directory) | Out-Null
}

& $Python -B (Join-Path $WorkDir "src\provenance.py") before
