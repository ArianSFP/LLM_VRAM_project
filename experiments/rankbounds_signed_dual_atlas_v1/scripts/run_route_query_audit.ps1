[CmdletBinding()]
param(
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$SourceDir = Join-Path $RepoRoot "experiments\rankbounds_token_certification_v1"
$ModelPath = Join-Path $RepoRoot "Qwen3.6-35B-A3B-Q8_0.gguf"
$TempRoot = Join-Path $WorkDir "tmp"
New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TempRoot "pycache"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPATH = Join-Path $WorkDir "src"
$env:TEMP = $TempRoot
$env:TMP = $TempRoot
$env:TMPDIR = $TempRoot
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

& $Python -B (Join-Path $WorkDir "src\route_query_study.py") `
    --work-dir $WorkDir `
    --source-dir $SourceDir `
    --model $ModelPath `
    --run-id "route_query_identity"

if ($LASTEXITCODE -ne 0) {
    throw "Route-query identity audit failed with exit code $LASTEXITCODE"
}
