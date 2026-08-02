[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'train_adjoint_bases' -Python $Python
Stop-BlockedStage -Context $context -StageName 'dynamic-adjoint basis training' -Reason 'adjoint_bases.py exposes controlled algorithms only; no authenticated genuine corpus manifest, split-bound training CLI, or Gate-B verifier exists.'
