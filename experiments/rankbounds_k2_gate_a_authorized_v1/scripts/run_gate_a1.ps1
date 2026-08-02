$ErrorActionPreference = 'Stop'
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$Python = Join-Path $RepoRoot 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
$env:TEMP = Join-Path $WorkDir 'tmp'
$env:TMP = $env:TEMP
& $Python -B (Join-Path $WorkDir 'src\gate_a1.py') decide
exit $LASTEXITCODE
