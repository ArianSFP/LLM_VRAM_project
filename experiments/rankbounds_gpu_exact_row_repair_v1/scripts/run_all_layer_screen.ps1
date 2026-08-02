param([string]$RunId = "all-layer-screen-not-run-20260802-01")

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
    & $Python -B -m src.stage_status --category "all_layer_screen" --run-id $RunId --stage "STAGE_E_SIXTEEN_POSITION_ALL_LAYER_SCREEN" --reason "authenticated_trace_has_only_layers_38_and_39_for_one_smoke_token;_all_40_layer_trace_unavailable"
    $RunExit = $LASTEXITCODE
} finally { Pop-Location }
if ($RunExit -ne 2) { throw "Unexpected all-layer status writer exit code $RunExit" }
throw "All-layer screen is UNAVAILABLE_NOT_RUN: authenticated all-layer trace is unavailable"
