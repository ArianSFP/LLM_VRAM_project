[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$NoWrite
)

$ErrorActionPreference = "Stop"

$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Program = Join-Path $WorkDir "src\baseline_reproduction.py"
$TestFile = Join-Path $WorkDir "tests\test_baseline_reproduction.py"
$TaskTemp = Join-Path $WorkDir "tmp\baseline_reproduction"
$PytestTemp = Join-Path $TaskTemp "pytest"
$SourceBranch = "agent/rankbounds-signed-dual-atlas-v1"
$ExpectedCommit = "81d8e59a7e20aac008e078aa88a5a02490adb0a1"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) {
    throw "Baseline program was not found: $Program"
}
if (-not (Test-Path -LiteralPath $TestFile -PathType Leaf)) {
    throw "Baseline tests were not found: $TestFile"
}

$ResolvedCommit = (& git -c "safe.directory=$($RepoRoot.Replace('\', '/'))" rev-parse $SourceBranch).Trim()
if ($LASTEXITCODE -ne 0) {
    throw "Could not resolve source branch: $SourceBranch"
}
if ($ResolvedCommit -ne $ExpectedCommit) {
    throw "Source branch moved: expected $ExpectedCommit, observed $ResolvedCommit"
}

New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null

$PriorDontWriteBytecode = $env:PYTHONDONTWRITEBYTECODE
$PriorHashSeed = $env:PYTHONHASHSEED
$PriorTemp = $env:TEMP
$PriorTmp = $env:TMP
$PriorTmpDir = $env:TMPDIR
$PriorPytestAddopts = $env:PYTEST_ADDOPTS

try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONHASHSEED = "0"
    $env:TEMP = $TaskTemp
    $env:TMP = $TaskTemp
    $env:TMPDIR = $TaskTemp
    $env:PYTEST_ADDOPTS = "-p no:cacheprovider"

    if (-not $SkipTests) {
        & $Python -B -m pytest `
            -p no:cacheprovider `
            --basetemp $PytestTemp `
            -q `
            $TestFile
        if ($LASTEXITCODE -ne 0) {
            throw "Deterministic baseline tests failed with exit code $LASTEXITCODE"
        }
    }

    $Arguments = @(
        "-B",
        $Program,
        "--repo-root", $RepoRoot,
        "--work-dir", $WorkDir,
        "--source-commit", $ResolvedCommit
    )
    if ($NoWrite) {
        $Arguments += "--no-write"
    }
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Baseline reproduction failed with exit code $LASTEXITCODE"
    }
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
    $env:TMPDIR = $PriorTmpDir
    $env:PYTEST_ADDOPTS = $PriorPytestAddopts
}
