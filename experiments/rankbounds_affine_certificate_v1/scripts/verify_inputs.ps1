param(
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$workDir = Split-Path -Parent $PSScriptRoot
$repository = Split-Path -Parent (Split-Path -Parent $workDir)
$sourceDir = Join-Path $repository "experiments\rankbounds_token_certification_v1"
$model = Join-Path $repository "Qwen3.6-35B-A3B-Q8_0.gguf"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $workDir "tmp\pycache"
& $Python (Join-Path $workDir "src\verify_inputs.py") `
    --work-dir $workDir `
    --repository $repository `
    --source-dir $sourceDir `
    --model $model
exit $LASTEXITCODE
