[CmdletBinding()]
param(
    [ValidateSet('Before', 'After')]
    [string]$Phase = 'Before'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir '..\..')).Path
$Python = Join-Path $RepoRoot 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
$TaskTemp = Join-Path $WorkDir (Join-Path 'tmp\verify_inputs' $Phase.ToLowerInvariant())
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
    & $Python -B (Join-Path $WorkDir 'src\input_verification.py') capture `
        --phase $Phase.ToLowerInvariant() --work-dir $WorkDir
    if ($LASTEXITCODE -ne 0) {
        throw "Input verification $Phase capture failed closed: $LASTEXITCODE"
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
