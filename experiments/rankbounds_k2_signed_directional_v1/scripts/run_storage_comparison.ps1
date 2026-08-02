[CmdletBinding()]
param([string]$Python)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '_stage_wrapper_common.ps1')
$context = Get-StageWrapperContext -ScriptName 'run_storage_comparison' -Python $Python
Stop-BlockedStage -Context $context -StageName 'database and storage scalability comparison' -Reason 'storage_accounting.py and expert_basis_database.py expose accounting primitives, but no authenticated operating-point manifest or scientific comparison CLI exists.'
