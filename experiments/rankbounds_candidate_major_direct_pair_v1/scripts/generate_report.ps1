[CmdletBinding()]
param(
    [ValidateRange(1, 1000000)]
    [int]$BootstrapReplicates = 2000
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PinnedPython = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $PinnedPython -PathType Leaf) { $PinnedPython } else { "python" }
$Program = Join-Path $WorkDir "src\reporting.py"

if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) {
    throw "Reporting program was not found: $Program"
}

$TaskTemp = Join-Path $WorkDir "tmp\final_reporting"
$Pycache = Join-Path $WorkDir "tmp\pycache"
New-Item -ItemType Directory -Force -Path $TaskTemp, $Pycache | Out-Null

$PriorDontWriteBytecode = $env:PYTHONDONTWRITEBYTECODE
$PriorPycachePrefix = $env:PYTHONPYCACHEPREFIX
$PriorHashSeed = $env:PYTHONHASHSEED
$PriorTemp = $env:TEMP
$PriorTmp = $env:TMP
try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONPYCACHEPREFIX = $Pycache
    $env:PYTHONHASHSEED = "0"
    $env:TEMP = $TaskTemp
    $env:TMP = $TaskTemp

    & $Python -B $Program --work-dir $WorkDir --bootstrap-replicates $BootstrapReplicates
    if ($LASTEXITCODE -ne 0) {
        throw "Final reporting failed closed with exit code $LASTEXITCODE"
    }
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONPYCACHEPREFIX = $PriorPycachePrefix
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
}
