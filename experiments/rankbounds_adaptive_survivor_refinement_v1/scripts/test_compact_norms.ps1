[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$SourceDir = Join-Path $RepoRoot "experiments\rankbounds_candidate_major_direct_pair_v1"
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$TaskTemp = Join-Path $WorkDir "tmp\norm_encoding_pilot"
$Pycache = Join-Path $WorkDir "tmp\pycache\norm_encoding_pilot"
$PytestTemp = Join-Path $WorkDir "tmp\pytest\norm_encoding_pilot"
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
    & $Python -B (Join-Path $WorkDir "src\compact_norms.py") --work-dir $WorkDir --source-dir $SourceDir
    if ($LASTEXITCODE -ne 0) { throw "Genuine norm-encoding pilot failed: $LASTEXITCODE" }
    & $Python -B -m pytest -p no:cacheprovider --basetemp $PytestTemp -q (Join-Path $WorkDir "tests\test_compact_norms.py")
    if ($LASTEXITCODE -ne 0) { throw "Compact norm tests failed: $LASTEXITCODE" }
}
finally {
    foreach($Name in $Prior.Keys) {
        if ($null -eq $Prior[$Name]) { Remove-Item "Env:$Name" -ErrorAction SilentlyContinue }
        else { Set-Item "Env:$Name" $Prior[$Name] }
    }
}
