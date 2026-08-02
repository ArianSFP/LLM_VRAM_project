param([string]$RunId = 'gate-a0-genuine-20260802-01')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    $runDir = Assert-UnderWorkDir (Join-Path $script:WorkDir "runs\gate_a0\$RunId")
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.gate_a0', '--run-id', $RunId, '--run-dir', $runDir) -ExpectedOutput (Join-Path $runDir 'summary.json')
} catch {
    Write-Error $_
    exit 1
}
