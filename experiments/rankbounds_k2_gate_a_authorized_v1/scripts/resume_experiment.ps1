param([Parameter(Mandatory = $true)][string]$RunDir)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    $safeRunDir = Assert-UnderWorkDir $RunDir
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.reporting', 'resume', '--run-dir', $safeRunDir)
} catch {
    Write-Error $_
    exit 1
}
