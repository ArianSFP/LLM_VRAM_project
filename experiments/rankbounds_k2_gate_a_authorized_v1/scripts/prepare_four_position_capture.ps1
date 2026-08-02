param(
    [Parameter(Mandatory = $true)][string]$RemotePlan,
    [Parameter(Mandatory = $true)][string]$Sequences,
    [Parameter(Mandatory = $true)][string]$OneTokenSummary,
    [string]$Output = (Join-Path (Split-Path -Parent $PSScriptRoot) 'runs\four_position_capture\sealed_remote_plan.json')
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    $safePlan = Assert-UnderWorkDir $RemotePlan
    $safeSequences = Assert-UnderWorkDir $Sequences
    $safeSummary = Assert-UnderWorkDir $OneTokenSummary
    $safeOutput = Assert-UnderWorkDir $Output
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.calibration_capture', 'prepare', '--remote-plan', $safePlan, '--sequences', $safeSequences, '--one-token-summary', $safeSummary, '--output', $safeOutput) -ExpectedOutput $safeOutput
    Write-Host 'Remote plan prepared locally. Explicit user approval is still required. No pod was contacted or started.'
} catch {
    Write-Error $_
    exit 1
}
