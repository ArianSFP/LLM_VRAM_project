[CmdletBinding()]
param(
    [switch]$AcknowledgeIrreversibleTestOpen,
    [string]$RunId = "frozen_test"
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Controller = Join-Path $WorkDir "src\operational_control.py"
$FrozenRunner = Join-Path $WorkDir "src\frozen_test.py"
$TaskTemp = Join-Path $WorkDir "tmp\frozen_test_control"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TaskTemp "pycache"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPATH = Join-Path $WorkDir "src"
$env:TEMP = $TaskTemp
$env:TMP = $TaskTemp
$env:TMPDIR = $TaskTemp

# Validate the hash-linked freeze before checking the human acknowledgement.
& $Python -B $Controller check-frozen --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) {
    throw "Frozen test refused: no valid passing frozen operating point."
}
if (-not $AcknowledgeIrreversibleTestOpen) {
    throw "Frozen test refused: pass -AcknowledgeIrreversibleTestOpen explicitly."
}
if (-not (Test-Path -LiteralPath $FrozenRunner -PathType Leaf)) {
    throw "Frozen test refused: the one-shot genuine test runner is unavailable."
}

& $Python -B $FrozenRunner --work-dir $WorkDir --run-id $RunId
if ($LASTEXITCODE -ne 0) {
    throw "Frozen test failed with exit code $LASTEXITCODE"
}
