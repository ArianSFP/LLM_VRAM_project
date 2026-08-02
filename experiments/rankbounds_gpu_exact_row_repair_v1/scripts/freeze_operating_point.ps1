param([string]$RunId = "operating-point-freeze-not-run-20260802-01")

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
    & $Python -B -m src.stage_status --category "operating_point" --run-id $RunId --stage "FREEZE_VALIDATION_OPERATING_POINT" --reason "validation_selection_unavailable;_config_frozen_operating_point_remains_NOT_FROZEN"
    $RunExit = $LASTEXITCODE
} finally { Pop-Location }
if ($RunExit -ne 2) { throw "Unexpected operating-point status writer exit code $RunExit" }
throw "Operating-point freeze is UNAVAILABLE_NOT_RUN: no validation selection exists"
