[CmdletBinding()]
param(
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe",
    [ValidateRange(1, 248320)]
    [int]$HeadChunkRows = 2048
)

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$TraceSourceDir = Join-Path $RepoRoot "experiments\rankbounds_token_certification_v1"
$ModelPath = Join-Path $RepoRoot "Qwen3.6-35B-A3B-Q8_0.gguf"

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"

& $Python -B (Join-Path $WorkDir "src\folded_head.py") `
    --work-dir $WorkDir `
    --source-dir $TraceSourceDir `
    --model $ModelPath `
    --run-id "folded_head" `
    --head-chunk-rows $HeadChunkRows
exit $LASTEXITCODE
