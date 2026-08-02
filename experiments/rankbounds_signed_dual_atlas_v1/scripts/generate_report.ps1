param(
    [string]$RunId = "final_report"
)

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned experiment Python is unavailable: $Python"
}

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TMP = Join-Path $WorkDir "tmp"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:PYTHONPATH = Join-Path $WorkDir "src"

New-Item -ItemType Directory -Force -Path $env:PYTHONPYCACHEPREFIX | Out-Null
New-Item -ItemType Directory -Force -Path $env:TMP | Out-Null

& $Python -B -m final_reporting --work-dir $WorkDir --run-id $RunId
if ($LASTEXITCODE -ne 0) {
    throw "Fail-closed final report generation failed with exit code $LASTEXITCODE"
}
