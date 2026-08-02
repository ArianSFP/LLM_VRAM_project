param(
    [int]$ExpertLimit = 16,
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
& $Python (Join-Path $WorkDir "src\repair_benchmark.py") `
    --work-dir $WorkDir `
    --source-dir (Join-Path $RepoRoot "experiments\rankbounds_token_certification_v1") `
    --model (Join-Path $RepoRoot "Qwen3.6-35B-A3B-Q8_0.gguf") `
    --expert-limit $ExpertLimit
exit $LASTEXITCODE
