[CmdletBinding()]
param(
    [string]$RepoRoot,
    [string]$WorkDir,
    [string]$Python
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $WorkDir) {
    $WorkDir = Split-Path -Parent $scriptDir
}
$WorkDir = [System.IO.Path]::GetFullPath($WorkDir)

if (-not $RepoRoot) {
    $RepoRoot = [System.IO.Path]::GetFullPath(
        (Join-Path $WorkDir '..\..')
    )
}
else {
    $RepoRoot = [System.IO.Path]::GetFullPath($RepoRoot)
}

if (-not $Python) {
    $preferredPython = Join-Path $RepoRoot 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $preferredPython -PathType Leaf) {
        $Python = $preferredPython
    }
    else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pythonCommand) {
            throw 'Python was not found. Pass -Python with an explicit interpreter path.'
        }
        $Python = $pythonCommand.Source
    }
}

$loader = Join-Path $WorkDir 'src\baseline_loader.py'
if (-not (Test-Path -LiteralPath $loader -PathType Leaf)) {
    throw "Baseline loader was not found: $loader"
}

$runTemp = Join-Path $WorkDir 'tmp\baseline_reproduction'
New-Item -ItemType Directory -Force -Path $runTemp | Out-Null

$savedEnvironment = @{
    PYTHONDONTWRITEBYTECODE = $env:PYTHONDONTWRITEBYTECODE
    PYTHONPYCACHEPREFIX = $env:PYTHONPYCACHEPREFIX
    TEMP = $env:TEMP
    TMP = $env:TMP
    TMPDIR = $env:TMPDIR
}

try {
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONPYCACHEPREFIX = Join-Path $runTemp 'pycache'
    $env:TEMP = $runTemp
    $env:TMP = $runTemp
    $env:TMPDIR = $runTemp

    & $Python -B $loader --repo-root $RepoRoot --work-dir $WorkDir
    if ($LASTEXITCODE -ne 0) {
        throw "Baseline authentication failed with exit code $LASTEXITCODE."
    }
}
finally {
    foreach ($name in $savedEnvironment.Keys) {
        $value = $savedEnvironment[$name]
        if ($null -eq $value) {
            Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue
        }
        else {
            Set-Item -Path "Env:$name" -Value $value
        }
    }
}

Write-Host "Authenticated Stage-0 baseline outputs: $(Join-Path $WorkDir 'runs\baseline_reproduction')"
