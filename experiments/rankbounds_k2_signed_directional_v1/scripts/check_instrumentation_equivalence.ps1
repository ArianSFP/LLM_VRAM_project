[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$CallbackDisabledDirectory,

    [Parameter(Mandatory = $true)]
    [string]$CallbackEnabledDirectory,

    [string]$OutputDirectory,
    [string]$Python
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$workDir = Split-Path -Parent $scriptDir
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $workDir '..\..'))
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $workDir 'artifacts\instrumentation_equivalence'
}

if (-not $Python) {
    $preferredPython = Join-Path $repoRoot 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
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

$program = Join-Path $workDir 'src\instrumentation_equivalence.py'
if (-not (Test-Path -LiteralPath $program -PathType Leaf)) {
    throw "Instrumentation comparator was not found: $program"
}

$runTemp = Join-Path $workDir 'tmp\instrumentation_equivalence'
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

    & $Python -B $program `
        --callback-disabled $CallbackDisabledDirectory `
        --callback-enabled $CallbackEnabledDirectory `
        --output-directory $OutputDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "Instrumentation equivalence failed with exit code $LASTEXITCODE."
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
