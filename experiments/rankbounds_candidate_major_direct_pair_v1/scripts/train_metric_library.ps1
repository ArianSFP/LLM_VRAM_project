[CmdletBinding()]
param(
    [string]$CoarseRunId = "validation",
    [string]$OutputRunId = "metric_library",
    [string]$DictionarySizes = "1,2,4"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Program = Join-Path $WorkDir "src\metric_pilot.py"
$Completion = Join-Path $WorkDir ("runs\{0}\checkpoints\run_complete.json" -f $CoarseRunId)

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) {
    throw "Controlled metric-pilot driver was not found: $Program"
}
if (-not (Test-Path -LiteralPath $Completion -PathType Leaf)) {
    throw "Authenticated full validation is not complete; metric pilot will not run: $Completion"
}

$TaskTemp = Join-Path $WorkDir "tmp\metric_library"
$Pycache = Join-Path $WorkDir "tmp\pycache"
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
    $env:PYTHONPATH = Join-Path $WorkDir "src"
    $env:OMP_NUM_THREADS = "1"
    $env:OPENBLAS_NUM_THREADS = "1"
    $env:MKL_NUM_THREADS = "1"

    & $Python -B $Program `
        --work-dir $WorkDir `
        --coarse-run-id $CoarseRunId `
        --output-run-id $OutputRunId `
        --dictionary-sizes $DictionarySizes
    if ($LASTEXITCODE -ne 0) {
        throw "Controlled GRADE-B metric pilot failed closed with exit code $LASTEXITCODE"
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
