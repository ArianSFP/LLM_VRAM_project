param([string]$RunId = "fresh-heldout-not-run-20260802-01")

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
    & $Python -B -m src.stage_status --category "fresh_heldout" --run-id $RunId --stage "STAGE_H_FRESH_HELDOUT" --reason "operating_point_not_frozen_and_fresh_heldout_not_authorized"
    $RunExit = $LASTEXITCODE
} finally { Pop-Location }
if ($RunExit -ne 2) { throw "Unexpected held-out status writer exit code $RunExit" }
throw "Fresh held-out evaluation is UNAVAILABLE_NOT_RUN and heldout_opened remains false"
