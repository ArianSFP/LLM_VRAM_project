[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$ForceRebuild
)

$ErrorActionPreference = "Stop"

$WorkDir = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Program = Join-Path $WorkDir "src\activation_codebook.py"
$TaskTemp = Join-Path $WorkDir "tmp\activation_codebook_study"
$PytestTemp = Join-Path $TaskTemp "pytest"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) {
    throw "Activation codebook program was not found: $Program"
}
New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null

$PriorDontWriteBytecode = $env:PYTHONDONTWRITEBYTECODE
$PriorHashSeed = $env:PYTHONHASHSEED
$PriorTemp = $env:TEMP
$PriorTmp = $env:TMP
$PriorTmpDir = $env:TMPDIR
$PriorPytestAddopts = $env:PYTEST_ADDOPTS
$PriorPythonPath = $env:PYTHONPATH

try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONHASHSEED = "0"
    $env:TEMP = $TaskTemp
    $env:TMP = $TaskTemp
    $env:TMPDIR = $TaskTemp
    $env:PYTEST_ADDOPTS = "-p no:cacheprovider"
    $env:PYTHONPATH = Join-Path $WorkDir "src"

    if (-not $SkipTests) {
        & $Python -B -m pytest `
            -p no:cacheprovider `
            --basetemp $PytestTemp `
            -q `
            (Join-Path $WorkDir "tests\test_activation_codebook.py") `
            (Join-Path $WorkDir "tests\test_activation_codebook_study.py")
        if ($LASTEXITCODE -ne 0) {
            throw "Activation codebook tests failed with exit code $LASTEXITCODE"
        }
    }

    $Arguments = @(
        "-B",
        $Program,
        "--repo-root", $RepoRoot,
        "--work-dir", $WorkDir
    )
    if ($ForceRebuild) {
        $Arguments += "--force-rebuild"
    }
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Activation codebook study failed with exit code $LASTEXITCODE"
    }
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
    $env:TMPDIR = $PriorTmpDir
    $env:PYTEST_ADDOPTS = $PriorPytestAddopts
    $env:PYTHONPATH = $PriorPythonPath
}
