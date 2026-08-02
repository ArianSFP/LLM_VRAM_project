[CmdletBinding()]
param(
    [string]$CoarseRunId = "validation",
    [string]$CascadeRunId = "validation_survivor_direct_d",
    [string]$OutputRunId = "multi_candidate",
    [int]$ChunkRows = 8192
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Authenticated Python environment is unavailable: $Python"
}
if ($ChunkRows -le 0) {
    throw "ChunkRows must be positive"
}
$CoarseCompletion = Join-Path $WorkDir ("runs\{0}\checkpoints\run_complete.json" -f $CoarseRunId)
$CascadeCompletion = Join-Path $WorkDir ("runs\{0}\checkpoints\run_complete.json" -f $CascadeRunId)
if (-not (Test-Path -LiteralPath $CoarseCompletion -PathType Leaf)) {
    throw "Top-one validation is not complete: $CoarseCompletion"
}
if (-not (Test-Path -LiteralPath $CascadeCompletion -PathType Leaf)) {
    throw "Top-one signed survivor cascade is not complete: $CascadeCompletion"
}

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:PYTHONHASHSEED = "0"
$env:TMP = Join-Path $WorkDir "tmp"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:PYTHONPATH = Join-Path $WorkDir "src"
& $Python -B (Join-Path $WorkDir "src\genuine_multi_candidate.py") `
    --work-dir $WorkDir `
    --coarse-run-id $CoarseRunId `
    --cascade-run-id $CascadeRunId `
    --output-run-id $OutputRunId `
    --chunk-rows $ChunkRows
if ($LASTEXITCODE -ne 0) { throw "Genuine top-two candidate proof failed or blocked" }
