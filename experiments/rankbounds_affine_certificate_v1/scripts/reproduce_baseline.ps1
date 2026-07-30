[CmdletBinding()]
param(
    [string]$SourceDir = "C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_token_certification_v1",
    [string]$WorkDir = "C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_affine_certificate_v1",
    [string]$PythonExe = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$SourceDir = [System.IO.Path]::GetFullPath($SourceDir)
$WorkDir = [System.IO.Path]::GetFullPath($WorkDir)
$PythonExe = [System.IO.Path]::GetFullPath($PythonExe)

if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "Pinned Python executable is unavailable: $PythonExe"
}
if (-not (Test-Path -LiteralPath $SourceDir -PathType Container)) {
    throw "SOURCE_DIR is unavailable: $SourceDir"
}
if (-not (Test-Path -LiteralPath $WorkDir -PathType Container)) {
    throw "WORK_DIR is unavailable: $WorkDir"
}

$env:PYTHONDONTWRITEBYTECODE = "1"
& $PythonExe `
    (Join-Path $WorkDir "src\baseline_reproduction.py") `
    --source-dir $SourceDir `
    --work-dir $WorkDir `
    --source-snapshot (Join-Path $WorkDir "provenance\source_before.json") `
    --run-dir (Join-Path $WorkDir "runs\baseline_reproduction") `
    --artifact (Join-Path $WorkDir "artifacts\baseline_reproduction.json")

if ($LASTEXITCODE -ne 0) {
    throw "Independent baseline reproduction failed with exit code $LASTEXITCODE"
}
