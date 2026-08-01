[CmdletBinding()]
param(
    [string]$SurvivorTable = "",
    [string]$PairStageTable = "",
    [int]$StartingWidth = 32
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$SourceDir = Join-Path $RepoRoot "experiments\rankbounds_candidate_major_direct_pair_v1"
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$TaskTemp = Join-Path $WorkDir "tmp\page_layout_pilot"
$Pycache = Join-Path $WorkDir "tmp\pycache\page_layout_pilot"
$PytestTemp = Join-Path $WorkDir "tmp\pytest\page_layout_pilot"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Pinned Python missing: $Python" }
New-Item -ItemType Directory -Force -Path $TaskTemp, $Pycache, $PytestTemp | Out-Null
$Prior = @{
    PYTHONDONTWRITEBYTECODE=$env:PYTHONDONTWRITEBYTECODE; PYTHONPYCACHEPREFIX=$env:PYTHONPYCACHEPREFIX
    PYTHONHASHSEED=$env:PYTHONHASHSEED; TEMP=$env:TEMP; TMP=$env:TMP; TMPDIR=$env:TMPDIR
    PYTHONPATH=$env:PYTHONPATH
}
try {
    $env:PYTHONDONTWRITEBYTECODE="1"; $env:PYTHONPYCACHEPREFIX=$Pycache; $env:PYTHONHASHSEED="0"
    $env:TEMP=$TaskTemp; $env:TMP=$TaskTemp; $env:TMPDIR=$TaskTemp; $env:PYTHONPATH=(Join-Path $WorkDir "src")
    $Arguments = @("-B", (Join-Path $WorkDir "src\page_layout.py"), "--work-dir", $WorkDir, "--source-dir", $SourceDir, "--starting-width", "$StartingWidth")
    if ($SurvivorTable) { $Arguments += @("--survivor-table", (Resolve-Path $SurvivorTable).Path) }
    if ($PairStageTable) { $Arguments += @("--pair-stage-table", (Resolve-Path $PairStageTable).Path) }
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Genuine page-layout pilot failed: $LASTEXITCODE" }
    & $Python -B -m pytest -p no:cacheprovider --basetemp $PytestTemp -q (Join-Path $WorkDir "tests\test_page_layout.py")
    if ($LASTEXITCODE -ne 0) { throw "Page-layout tests failed: $LASTEXITCODE" }
}
finally {
    foreach($Name in $Prior.Keys) {
        if ($null -eq $Prior[$Name]) { Remove-Item "Env:$Name" -ErrorAction SilentlyContinue }
        else { Set-Item "Env:$Name" $Prior[$Name] }
    }
}
