[CmdletBinding()]
param(
    [ValidateSet(32, 64, 128)]
    [int]$MaxRank = 128,
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$SourceDir = Join-Path $RepoRoot "experiments\rankbounds_signed_dual_atlas_v1"
$TraceSourceDir = Join-Path $RepoRoot "experiments\rankbounds_token_certification_v1"
$Model = Join-Path $RepoRoot "Qwen3.6-35B-A3B-Q8_0.gguf"

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"
$env:PYTHONHASHSEED = "0"

& $Python -B (Join-Path $WorkDir "src\genuine_factor_pilot.py") `
    --work-dir $WorkDir `
    --source-dir $SourceDir `
    --trace-source-dir $TraceSourceDir `
    --model $Model `
    --max-rank $MaxRank
exit $LASTEXITCODE

