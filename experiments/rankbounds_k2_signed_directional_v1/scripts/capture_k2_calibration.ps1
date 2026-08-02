[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'capture_k2_calibration' -Python $Python
Stop-BlockedStage -Context $context -StageName 'K=2 calibration capture' -Reason 'only the authenticated one-token smoke producer exists; no independent-sequence four-position calibration capture driver and no pre-capture Gate-A authorization are implemented.'
