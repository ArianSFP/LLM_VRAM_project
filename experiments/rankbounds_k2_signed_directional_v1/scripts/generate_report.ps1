[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'generate_report' -Python $Python
$program = Join-Path $context.WorkDir 'src\finalize_blocked_report.py'
if (-not (Test-Path -LiteralPath $program -PathType Leaf)) {
    throw "Final report driver was not found: $program"
}
Invoke-StagePython -Context $context -Arguments @(
    $program,
    '--work-dir', $context.WorkDir
) | Write-Output
