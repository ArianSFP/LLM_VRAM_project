$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = $env:TEMP
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"
New-Item -ItemType Directory -Force -Path $env:TEMP, $env:PYTHONPYCACHEPREFIX | Out-Null
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
& $Python -B (Join-Path $WorkDir "src\gate_a_contract.py") evaluate
if ($LASTEXITCODE -ne 0) { throw "Gate A is FAIL or BLOCKED; inspect runs\gate_a\gate-a-20260802-01" }

