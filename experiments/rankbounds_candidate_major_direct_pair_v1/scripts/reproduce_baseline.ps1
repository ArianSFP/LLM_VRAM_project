[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Program = Join-Path $WorkDir "src\baseline_reproduction.py"
$TestFile = Join-Path $WorkDir "tests\test_baseline_reproduction.py"
$TaskTemp = Join-Path $WorkDir "tmp\baseline_reproduction"
$Pycache = Join-Path $WorkDir "tmp\pycache"
$PytestTemp = Join-Path $WorkDir "tmp\baseline_pytest"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) {
    throw "Baseline program was not found: $Program"
}

New-Item -ItemType Directory -Force -Path $TaskTemp, $Pycache | Out-Null
$PriorDontWriteBytecode = $env:PYTHONDONTWRITEBYTECODE
$PriorPycachePrefix = $env:PYTHONPYCACHEPREFIX
$PriorHashSeed = $env:PYTHONHASHSEED
$PriorTemp = $env:TEMP
$PriorTmp = $env:TMP
$PriorTmpDir = $env:TMPDIR
try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONPYCACHEPREFIX = $Pycache
    $env:PYTHONHASHSEED = "0"
    $env:TEMP = $TaskTemp
    $env:TMP = $TaskTemp
    $env:TMPDIR = $TaskTemp

    & $Python -B $Program --repo-root $RepoRoot --work-dir $WorkDir
    if ($LASTEXITCODE -ne 0) {
        throw "Baseline authentication failed closed with exit code $LASTEXITCODE"
    }

    & $Python -B -m pytest -p no:cacheprovider --basetemp $PytestTemp -q $TestFile
    if ($LASTEXITCODE -ne 0) {
        throw "Baseline controlled tests failed with exit code $LASTEXITCODE"
    }
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONPYCACHEPREFIX = $PriorPycachePrefix
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
    $env:TMPDIR = $PriorTmpDir
}
