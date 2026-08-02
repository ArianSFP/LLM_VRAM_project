[CmdletBinding()]
param(
    [string]$Python =
        "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$WorkDir = [System.IO.Path]::GetFullPath(
    (Split-Path -Parent (Split-Path -Parent $PSCommandPath))
)
$Program = Join-Path $WorkDir "src\final_reporting.py"
$ControlledTest = Join-Path $WorkDir "tests\test_final_reporting.py"
$TaskTemp = Join-Path $WorkDir "tmp\generate_report"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned Python interpreter is missing: $Python"
}
if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) {
    throw "Final reporting program is missing: $Program"
}
if (-not (Test-Path -LiteralPath $ControlledTest -PathType Leaf)) {
    throw "Controlled reporting tests are missing: $ControlledTest"
}

New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null
$PriorDontWriteBytecode = $env:PYTHONDONTWRITEBYTECODE
$PriorPycache = $env:PYTHONPYCACHEPREFIX
$PriorHashSeed = $env:PYTHONHASHSEED
$PriorTemp = $env:TEMP
$PriorTmp = $env:TMP
$PriorTmpDir = $env:TMPDIR
try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
    $env:PYTHONHASHSEED = "0"
    $env:TEMP = $TaskTemp
    $env:TMP = $TaskTemp
    $env:TMPDIR = $TaskTemp

    & $Python -B -m pytest -q -p no:cacheprovider $ControlledTest
    if ($LASTEXITCODE -ne 0) {
        throw "Controlled final-reporting tests failed; no report was generated."
    }

    & $Python -B $Program --work-dir $WorkDir
    if ($LASTEXITCODE -ne 0) {
        throw "Final reporting failed closed with exit code $LASTEXITCODE"
    }
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONPYCACHEPREFIX = $PriorPycache
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
    $env:TMPDIR = $PriorTmpDir
}
