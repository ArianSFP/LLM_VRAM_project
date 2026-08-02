$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"
& $Python -B (Join-Path $WorkDir "src\backend_row_kernel.py") audit-genuine
if ($LASTEXITCODE -ne 0) { throw "Pinned backend row audit failed" }

