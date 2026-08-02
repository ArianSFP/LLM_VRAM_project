param(
    [switch]$Finalize,
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$workDir = Split-Path -Parent $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $workDir "tmp\pycache"
$arguments = @((Join-Path $workDir "src\verify_isolation.py"))
if ($Finalize) { $arguments += "--finalize" }
& $Python @arguments
exit $LASTEXITCODE

