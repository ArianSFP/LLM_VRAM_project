param(
    [Parameter(Mandatory = $true)][string]$SealedPlan,
    [Parameter(Mandatory = $true)][string]$ApprovalMarker,
    [string]$Output = (Join-Path (Split-Path -Parent $PSScriptRoot) 'runs\four_position_capture\local_execution_authorization.json')
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    $safePlan = Assert-UnderWorkDir $SealedPlan
    $safeMarker = Assert-UnderWorkDir $ApprovalMarker
    $safeOutput = Assert-UnderWorkDir $Output
    if (-not (Test-Path -LiteralPath $safeMarker -PathType Leaf)) { throw 'Explicit user approval marker is absent; capture is refused.' }
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.calibration_capture', 'validate-approval', '--sealed-plan', $safePlan, '--approval-marker', $safeMarker, '--output', $safeOutput) -ExpectedOutput $safeOutput
    Write-Host 'Approval marker validated locally. This script does not contact RunPod and did not execute the remote command.'
} catch {
    Write-Error $_
    exit 1
}
