[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'freeze_operating_point' -Python $Python
Stop-BlockedStage -Context $context -StageName 'validation operating-point freeze' -Reason 'no complete validation result set satisfies the applicable gates, and no hash-bound freeze/selection driver exists; the placeholder config will not be rewritten.'
