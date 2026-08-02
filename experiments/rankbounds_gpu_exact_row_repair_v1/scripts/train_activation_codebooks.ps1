param([string]$RunId = "activation-codebooks-not-run-20260802-01")

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = $env:TEMP
Push-Location $WorkDir
try {
    & $Python -B -m src.activation_codebooks --run-id $RunId
    $RunExit = $LASTEXITCODE
} finally { Pop-Location }
if ($RunExit -ne 2) { throw "Unexpected activation-codebook gate exit code $RunExit" }
throw "Activation codebooks are UNAVAILABLE_NOT_RUN: conditional scientific prerequisites are not established"
