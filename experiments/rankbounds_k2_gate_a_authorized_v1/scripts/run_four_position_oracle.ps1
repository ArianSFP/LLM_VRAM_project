param(
    [Parameter(Mandatory = $true)][string]$CaptureInventory,
    [string]$Output = (Join-Path (Split-Path -Parent $PSScriptRoot) 'runs\four_position_oracle\capture_inventory_authorization.json')
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    $safeInventory = Assert-UnderWorkDir $CaptureInventory
    $safeOutput = Assert-UnderWorkDir $Output
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.calibration_capture', 'validate-inventory', '--inventory', $safeInventory, '--output', $safeOutput) -ExpectedOutput $safeOutput
    Write-Host 'Capture inventory authenticated locally. No four-position oracle was run by this validation-only script.'
} catch {
    Write-Error $_
    exit 1
}
