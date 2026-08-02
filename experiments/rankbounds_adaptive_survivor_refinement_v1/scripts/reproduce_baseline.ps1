[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$TaskTemp = Join-Path $WorkDir "tmp\baseline"
$Pycache = Join-Path $WorkDir "tmp\pycache\baseline"
$PytestTemp = Join-Path $WorkDir "tmp\pytest\baseline"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Pinned Python missing: $Python" }
New-Item -ItemType Directory -Force -Path $TaskTemp, $Pycache, $PytestTemp | Out-Null
$old = @{
    PYTHONDONTWRITEBYTECODE=$env:PYTHONDONTWRITEBYTECODE; PYTHONPYCACHEPREFIX=$env:PYTHONPYCACHEPREFIX
    PYTHONHASHSEED=$env:PYTHONHASHSEED; TEMP=$env:TEMP; TMP=$env:TMP; TMPDIR=$env:TMPDIR
}
try {
    $env:PYTHONDONTWRITEBYTECODE="1"; $env:PYTHONPYCACHEPREFIX=$Pycache; $env:PYTHONHASHSEED="0"
    $env:TEMP=$TaskTemp; $env:TMP=$TaskTemp; $env:TMPDIR=$TaskTemp
    & $Python -B (Join-Path $WorkDir "src\baseline_loader.py") --repo-root $RepoRoot --work-dir $WorkDir
    if ($LASTEXITCODE -ne 0) { throw "Baseline authentication failed: $LASTEXITCODE" }
    & $Python -B -m pytest -p no:cacheprovider --basetemp $PytestTemp -q (Join-Path $WorkDir "tests\test_baseline_loader.py")
    if ($LASTEXITCODE -ne 0) { throw "Baseline tests failed: $LASTEXITCODE" }
}
finally {
    foreach($name in $old.Keys) { Set-Item -Path "Env:$name" -Value $old[$name] }
}

