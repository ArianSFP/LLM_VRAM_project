[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'run_signed_swiglu' -Python $Python
Stop-BlockedStage -Context $context -StageName 'signed directional SwiGLU experiment' -Reason 'signed_swiglu.py and swiglu_remainder.py provide mathematical primitives, but there is no authenticated payload runner, Gate-C evidence verifier, or scientific result writer.'
