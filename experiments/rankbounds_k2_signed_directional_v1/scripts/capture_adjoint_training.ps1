[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'capture_adjoint_training' -Python $Python
Stop-BlockedStage -Context $context -StageName 'genuine adjoint training capture' -Reason 'Gate B has no authenticated genuine passing artifact and no bounded independent-sequence adjoint-capture producer is implemented.'
