param(
    [string]$RunId = "genuine-l39-b32-exact-block-20260802-01",
    [int]$RowCount = 2048,
    [double]$MaxMinutes = 20.0
)

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP, $env:PYTHONPYCACHEPREFIX | Out-Null
if (-not (Test-Path -LiteralPath $Python)) { throw "Pinned repository Python not found: $Python" }
Push-Location $WorkDir
try {
    & $Python -B -m src.exact_block_pilot --run-id $RunId --row-count $RowCount --max-minutes $MaxMinutes
    $RunExit = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($RunExit -ne 0) { throw "Exact-block refinement pilot failed closed with exit code $RunExit" }
