[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'run_router_stability' -Python $Python
Stop-BlockedStage -Context $context -StageName 'layer-39 router stability certification' -Reason 'no passing fixed-route Gate-F artifact exists, and src/router_certificate.py plus an authenticated complete non-selected-expert logit-bound driver are absent.'
