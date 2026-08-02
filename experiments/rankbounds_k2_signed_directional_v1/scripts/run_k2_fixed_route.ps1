[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'run_k2_fixed_route' -Python $Python
Stop-BlockedStage -Context $context -StageName 'Grade-B2_FR fixed-route K=2 propagation' -Reason 'Gates A, B, D, and E do not have authenticated passing artifacts, and src/k2_fixed_route.py plus an observed-operation scientific driver are absent.'
