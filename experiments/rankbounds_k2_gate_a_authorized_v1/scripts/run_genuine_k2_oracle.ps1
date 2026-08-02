param(
    [string]$RunId = 'genuine-grade-b1-k2-20260802-01',
    [string]$FactoryRunId = 'genuine-k2-oracle-factory-20260802-01',
    [ValidateSet(2, 8, 32)]
    [int]$CompetitorCount = 32
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    if ($env:RANKBOUNDS_PYTHON) { $script:ExperimentPython = $env:RANKBOUNDS_PYTHON }
    Set-ExperimentEnvironment
    $expected = Join-Path $script:WorkDir 'artifacts\k2_precision_progression.csv'
    Invoke-ExperimentPython -PythonArguments @(
        '-m', 'src.genuine_grade_b1_runner', 'run-grade-b1',
        '--run-id', $RunId, '--factory-run-id', $FactoryRunId,
        '--competitor-count', "$CompetitorCount"
    ) -ExpectedOutput $expected
} catch {
    Write-Error $_
    exit 1
}
