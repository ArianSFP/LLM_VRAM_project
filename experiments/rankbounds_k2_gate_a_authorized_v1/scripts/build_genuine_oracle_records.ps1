param([string]$RunId = 'genuine-k2-oracle-factory-20260802-01')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    if ($env:RANKBOUNDS_PYTHON) { $script:ExperimentPython = $env:RANKBOUNDS_PYTHON }
    Set-ExperimentEnvironment
    $expected = Join-Path $script:WorkDir 'artifacts\genuine_oracle_factory_audit.csv'
    Invoke-ExperimentPython -PythonArguments @(
        '-m', 'src.genuine_grade_b1_runner', 'build-record', '--run-id', $RunId,
        '--competitor-limit', '32'
    ) -ExpectedOutput $expected
} catch {
    Write-Error $_
    exit 1
}
