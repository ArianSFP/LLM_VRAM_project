param(
    [string]$RunId = 'pre-gate-a-k2-genuine-20260802-01',
    [int]$CompetitorLimit = 32
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    if ($CompetitorLimit -lt 32) { throw 'CompetitorLimit must be at least 32.' }
    $expected = Join-Path $script:WorkDir "runs\pre_gate_a_k2_diagnostic\$RunId\summary.json"
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.k2_down_geometry', '--run-id', $RunId, '--competitor-limit', "$CompetitorLimit") -ExpectedOutput $expected
} catch {
    Write-Error $_
    exit 1
}
