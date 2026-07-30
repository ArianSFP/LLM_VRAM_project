param(
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$workDir = Split-Path -Parent $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $workDir "tmp\pycache"
# The gate validates authorization and hashes before importing or invoking any
# evaluator capable of reading the test traces.
& $Python (Join-Path $workDir "src\frozen_test_gate.py")
exit $LASTEXITCODE

