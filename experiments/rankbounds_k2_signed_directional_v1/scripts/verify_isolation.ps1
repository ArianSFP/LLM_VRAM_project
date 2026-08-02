[CmdletBinding()]
param(
    [switch]$CaptureAfter
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir '..\..')).Path
$Python = Join-Path $RepoRoot 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
$TaskTemp = Join-Path $WorkDir 'tmp\verify_isolation'
$Pycache = Join-Path $TaskTemp 'pycache'

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned Python missing: $Python"
}
New-Item -ItemType Directory -Force -Path $TaskTemp, $Pycache | Out-Null

$Prior = @{
    PYTHONDONTWRITEBYTECODE = $env:PYTHONDONTWRITEBYTECODE
    PYTHONPYCACHEPREFIX = $env:PYTHONPYCACHEPREFIX
    PYTHONHASHSEED = $env:PYTHONHASHSEED
    TEMP = $env:TEMP
    TMP = $env:TMP
    TMPDIR = $env:TMPDIR
}
try {
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONPYCACHEPREFIX = $Pycache
    $env:PYTHONHASHSEED = '0'
    $env:TEMP = $TaskTemp
    $env:TMP = $TaskTemp
    $env:TMPDIR = $TaskTemp
    if ($CaptureAfter) {
        & $Python -B (Join-Path $WorkDir 'src\input_verification.py') capture `
            --phase after --work-dir $WorkDir
        if ($LASTEXITCODE -ne 0) {
            throw "After-state capture failed closed: $LASTEXITCODE"
        }
    }
    & $Python -B (Join-Path $WorkDir 'src\input_verification.py') compare `
        --work-dir $WorkDir
    if ($LASTEXITCODE -ne 0) {
        throw "Isolation comparison failed closed: $LASTEXITCODE"
    }
}
finally {
    foreach ($Name in $Prior.Keys) {
        if ($null -eq $Prior[$Name]) {
            Remove-Item -Path "Env:$Name" -ErrorAction SilentlyContinue
        }
        else {
            Set-Item -Path "Env:$Name" -Value $Prior[$Name]
        }
    }
}
