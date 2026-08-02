[CmdletBinding()]
param(
    [switch]$ApproveHeldout,
    [string]$Python
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'run_new_heldout' -Python $Python
$approvalState = if ($ApproveHeldout) { 'approval supplied, but prerequisites remain unmet' } else { 'explicit held-out approval absent' }
Stop-BlockedStage -Context $context -StageName 'new held-out evaluation' -Reason "$approvalState; no frozen authenticated operating point, implementation freeze, untouched-payload authorization, or held-out driver exists."
