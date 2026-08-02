[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'train_adjoint_landmarks' -Python $Python
Stop-BlockedStage -Context $context -StageName 'adjoint landmark training' -Reason 'adjoint_landmarks.py exposes controlled algorithms only; no authenticated genuine corpus manifest, split-bound training CLI, or Gate-B verifier exists.'
