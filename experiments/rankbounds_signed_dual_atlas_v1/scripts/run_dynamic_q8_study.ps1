[CmdletBinding()]
param(
    [switch]$JustifiedGenuine,
    [string]$RunId = "dynamic_q8"
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Controller = Join-Path $WorkDir "src\operational_control.py"
$GenuineRunner = Join-Path $WorkDir "src\dynamic_q8_study.py"
$TaskTemp = Join-Path $WorkDir "tmp\dynamic_q8_control"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TaskTemp "pycache"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPATH = Join-Path $WorkDir "src"
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"
$env:TEMP = $TaskTemp
$env:TMP = $TaskTemp
$env:TMPDIR = $TaskTemp

if (-not $JustifiedGenuine) {
    & $Python -B -m pytest `
        -p no:cacheprovider `
        --basetemp (Join-Path $TaskTemp "pytest") `
        -q `
        (Join-Path $WorkDir "tests\test_dynamic_q8_head.py")
    if ($LASTEXITCODE -ne 0) {
        throw "Controlled synthetic dynamic-Q8 tests failed."
    }
    Write-Output "Synthetic dynamic-Q8 tests only; no genuine trace or Grade-C run was attempted."
    exit 0
}

& $Python -B $Controller check-dynamic --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) {
    throw "Genuine dynamic-Q8 study refused: continuous validation gate is not justified."
}
if (-not (Test-Path -LiteralPath $GenuineRunner -PathType Leaf)) {
    throw "Genuine dynamic-Q8 study refused: a pinned-backend study driver is unavailable."
}

& $Python -B $GenuineRunner --work-dir $WorkDir --run-id $RunId
if ($LASTEXITCODE -ne 0) {
    throw "Genuine dynamic-Q8 study failed with exit code $LASTEXITCODE"
}
