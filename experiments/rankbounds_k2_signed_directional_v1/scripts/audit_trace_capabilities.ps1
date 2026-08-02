[CmdletBinding()]
param(
    [string]$WorkDir = '',
    [string]$PythonExecutable = 'python'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

if ([string]::IsNullOrWhiteSpace($WorkDir)) {
    $WorkDir = Split-Path -Parent $PSScriptRoot
}

$resolvedWorkDir = (Resolve-Path -LiteralPath $WorkDir).Path
$sourcePath = Join-Path $resolvedWorkDir 'src\trace_capability.py'
$configPath = Join-Path $resolvedWorkDir 'config\trace_capture.json'
$taskTemp = Join-Path $resolvedWorkDir 'tmp\trace_capability'

if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
    throw "Trace capability implementation is missing: $sourcePath"
}
if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
    throw "Trace capture configuration is missing: $configPath"
}

New-Item -ItemType Directory -Force -Path $taskTemp | Out-Null
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $taskTemp 'pycache'
$env:TEMP = $taskTemp
$env:TMP = $taskTemp

& $PythonExecutable -B $sourcePath audit --work-dir $resolvedWorkDir --config $configPath
if ($LASTEXITCODE -ne 0) {
    throw "Trace capability audit failed with exit code $LASTEXITCODE"
}
