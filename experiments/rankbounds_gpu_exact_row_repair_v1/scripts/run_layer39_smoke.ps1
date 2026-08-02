param(
    [string]$RunId = "genuine-layer39-all-widths-20260802-01",
    [string]$BlockWidths = "512,256,128,64,32,16,8,4,2,1",
    [string]$NormEncodings = "float64_reference,float32_upward,float16_upward"
)

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = $env:TEMP
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"
New-Item -ItemType Directory -Force -Path $env:TEMP, $env:PYTHONPYCACHEPREFIX | Out-Null
if (-not (Test-Path -LiteralPath $Python)) { throw "Pinned repository Python not found: $Python" }
Push-Location $WorkDir
try {
    & $Python -B -m src.smoke_runner --run-id $RunId --layers "39" --block-widths $BlockWidths --norm-encodings $NormEncodings
    $RunExit = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($RunExit -ne 0) { throw "Layer-39 smoke failed closed with exit code $RunExit" }
