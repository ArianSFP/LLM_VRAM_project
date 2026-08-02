param([string]$RunId = "validation-not-run-20260802-01")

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
    & $Python -B -m src.stage_status --category "validation" --run-id $RunId --stage "STAGE_F_SIXTY_FOUR_POSITION_VALIDATION" --reason "whole_sequence_validation_split_and_all_layer_capture_unavailable"
    $RunExit = $LASTEXITCODE
} finally { Pop-Location }
if ($RunExit -ne 2) { throw "Unexpected validation status writer exit code $RunExit" }
throw "Validation is UNAVAILABLE_NOT_RUN: whole-sequence validation inputs are unavailable"
