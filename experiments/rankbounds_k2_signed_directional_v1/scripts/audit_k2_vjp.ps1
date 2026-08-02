[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'audit_k2_vjp' -Python $Python
Stop-BlockedStage -Context $context -StageName 'authenticated K=2 VJP audit' -Reason 'VJP primitives and controlled tests exist, but no producer-bound genuine audit CLI currently authenticates the replay graph, derivative tape, candidate/competitor identities, and output harness.'
