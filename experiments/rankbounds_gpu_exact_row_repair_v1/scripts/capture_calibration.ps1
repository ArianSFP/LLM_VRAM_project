param([string]$RunId = "capture-calibration-not-run-20260802-01")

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
    & $Python -B -m src.stage_status --category "capture_calibration" --run-id $RunId --stage "CAPTURE_3_FOUR_POSITION_CALIBRATION" --reason "new_capture_not_authorized_and_Gate_A_not_passed"
    $RunExit = $LASTEXITCODE
} finally { Pop-Location }
if ($RunExit -ne 2) { throw "Unexpected calibration status writer exit code $RunExit" }
throw "Calibration capture is UNAVAILABLE_NOT_RUN: new capture is not authorized and Gate A has not passed"
