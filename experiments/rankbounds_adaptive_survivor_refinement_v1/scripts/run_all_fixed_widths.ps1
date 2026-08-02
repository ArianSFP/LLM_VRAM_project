param(
    [string]$WorkDir = (Split-Path -Parent $PSScriptRoot)
)
$ErrorActionPreference = "Stop"
$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
New-Item -ItemType Directory -Force -Path $env:PYTHONPYCACHEPREFIX, $env:TEMP | Out-Null
& $Python -B (Join-Path $WorkDir "src\fixed_width_cascade.py") --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) { throw "fixed-width cascade failed: $LASTEXITCODE" }

