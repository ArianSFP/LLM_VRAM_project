$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.reporting', 'bootstrap')
} catch {
    Write-Error $_
    exit 1
}
