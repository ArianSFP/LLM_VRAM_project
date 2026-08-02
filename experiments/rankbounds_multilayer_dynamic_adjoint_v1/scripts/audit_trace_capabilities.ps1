[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$TaskTemp = Join-Path $WorkDir "tmp\trace_capability"
$Pycache = Join-Path $TaskTemp "pycache"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Pinned Python missing: $Python" }
New-Item -ItemType Directory -Force -Path $TaskTemp, $Pycache | Out-Null
$old = @{
    PYTHONDONTWRITEBYTECODE=$env:PYTHONDONTWRITEBYTECODE
    PYTHONPYCACHEPREFIX=$env:PYTHONPYCACHEPREFIX
    PYTHONHASHSEED=$env:PYTHONHASHSEED
    TEMP=$env:TEMP
    TMP=$env:TMP
    TMPDIR=$env:TMPDIR
}
try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONPYCACHEPREFIX = $Pycache
    $env:PYTHONHASHSEED = "0"
    $env:TEMP = $TaskTemp
    $env:TMP = $TaskTemp
    $env:TMPDIR = $TaskTemp
    & $Python -B (Join-Path $WorkDir "src\trace_capability.py") --repo-root $RepoRoot --work-dir $WorkDir
    if ($LASTEXITCODE -ne 0) { throw "Trace capability audit failed: $LASTEXITCODE" }
}
finally {
    foreach ($name in $old.Keys) {
        if ($null -eq $old[$name]) { Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue }
        else { Set-Item -Path "Env:$name" -Value $old[$name] }
    }
}
