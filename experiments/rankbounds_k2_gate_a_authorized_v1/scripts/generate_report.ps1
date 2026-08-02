param(
    [string]$RunId = 'reporting-snapshot-20260802-01',
    [string]$UnavailableReason = 'scientific stage not executed or not authorized'
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    $expected = Join-Path $script:WorkDir "runs\reporting\$RunId\summary.json"
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.reporting', 'generate', '--run-id', $RunId, '--placeholder-reason', $UnavailableReason) -ExpectedOutput $expected
} catch {
    Write-Error $_
    exit 1
}
