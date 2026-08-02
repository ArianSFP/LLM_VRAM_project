[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ValidationGate,

    [Parameter(Mandatory = $true)]
    [string]$Selection,

    [switch]$AuthorizeTest
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Program = Join-Path $WorkDir "src\operational_control.py"
$ResolvedGate = (Resolve-Path -LiteralPath $ValidationGate).Path
$ResolvedSelection = (Resolve-Path -LiteralPath $Selection).Path
$TaskTemp = Join-Path $WorkDir "tmp\freeze_operating_point"

New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null
$PriorDontWriteBytecode = $env:PYTHONDONTWRITEBYTECODE
$PriorHashSeed = $env:PYTHONHASHSEED
$PriorTemp = $env:TEMP
$PriorTmp = $env:TMP
$PriorTmpDir = $env:TMPDIR
try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONHASHSEED = "0"
    $env:TEMP = $TaskTemp
    $env:TMP = $TaskTemp
    $env:TMPDIR = $TaskTemp
    $Arguments = @(
        "-B", $Program, "freeze",
        "--repo-root", $RepoRoot,
        "--work-dir", $WorkDir,
        "--validation-gate", $ResolvedGate,
        "--selection", $ResolvedSelection
    )
    if ($AuthorizeTest) {
        $Arguments += "--authorize-test"
    }
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Operating-point freeze failed closed with exit code $LASTEXITCODE"
    }
}
finally {
    $env:PYTHONDONTWRITEBYTECODE = $PriorDontWriteBytecode
    $env:PYTHONHASHSEED = $PriorHashSeed
    $env:TEMP = $PriorTemp
    $env:TMP = $PriorTmp
    $env:TMPDIR = $PriorTmpDir
}
