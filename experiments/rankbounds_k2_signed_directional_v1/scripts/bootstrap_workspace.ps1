[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')

$context = Get-StageWrapperContext -ScriptName 'bootstrap_workspace' -Python $Python
$requiredDirectories = @(
    'config', 'provenance', 'src', 'tests', 'scripts', 'traces', 'databases',
    'artifacts', 'runs', 'plots', 'build', 'tmp', 'vendor'
)
foreach ($relative in $requiredDirectories) {
    New-Item -ItemType Directory -Force -Path (Join-Path $context.WorkDir $relative) | Out-Null
}

$probe = Join-Path $context.WorkDir 'scripts\_stage_wrapper_probe.py'
if (-not (Test-Path -LiteralPath $probe -PathType Leaf)) {
    throw "Stage-wrapper bootstrap probe was not found: $probe"
}
$arguments = @($probe, 'bootstrap', '--work-dir', $context.WorkDir)
foreach ($relative in $requiredDirectories) {
    $arguments += @('--required-directory', $relative)
}
Invoke-StagePython -Context $context -Arguments $arguments | Out-Null
Write-Host "Workspace structure verified below $($context.WorkDir). No scientific result was created."
