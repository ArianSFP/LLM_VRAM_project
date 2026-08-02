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
& $Python -B (Join-Path $WorkDir "src\cache_alignment.py") --model (Join-Path $RepoRoot "Qwen3.6-35B-A3B-Q8_0.gguf")
if ($LASTEXITCODE -ne 0) { throw "Cache-forward alignment is FAIL or BLOCKED; inspect runs\gate_a\cache-alignment-20260802-01" }

