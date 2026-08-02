[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'resume_experiment' -Python $Python
Stop-BlockedStage -Context $context -StageName 'automatic experiment resume' -Reason 'no authenticated checkpoint state machine maps current blockers to a safe next stage; use the explicit stage wrapper after its named gate and driver become available.'
