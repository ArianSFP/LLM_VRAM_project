$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TMP = Join-Path $WorkDir "tmp"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:PYTHONPATH = Join-Path $WorkDir "src"
& $Python -B (Join-Path $WorkDir "src\genuine_direct_pair.py") --work-dir $WorkDir --stage validation --chunk-rows 8192 --no-persist-endpoints
if ($LASTEXITCODE -ne 0) { throw "Full validation bounds failed" }
