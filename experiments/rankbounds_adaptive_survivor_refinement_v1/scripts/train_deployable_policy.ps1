param(
    [string]$WorkDir = (Split-Path -Parent $PSScriptRoot)
)
$ErrorActionPreference = "Stop"
$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
& $Python -B (Join-Path $WorkDir "src\deployable_policy.py") --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) { throw "deployable policy evaluation failed: $LASTEXITCODE" }

