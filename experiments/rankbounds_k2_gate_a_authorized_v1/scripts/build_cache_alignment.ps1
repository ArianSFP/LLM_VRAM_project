param(
    [string]$RunId = 'cache-forward-alignment-genuine-20260802-01',
    [string]$FreezePath = (Join-Path (Split-Path -Parent $PSScriptRoot) 'provenance\gate_a1_freeze_corrected_bookkeeping.json')
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    $safeFreeze = Assert-UnderWorkDir $FreezePath
    if (-not (Test-Path -LiteralPath $safeFreeze -PathType Leaf)) { throw "Gate-A1 freeze is absent: $safeFreeze" }
    $expected = Join-Path $script:WorkDir 'artifacts\cache_forward_alignment.json'
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.replay_authorization', 'freeze')
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.replay_authorization', 'run', '--run-id', $RunId) -ExpectedOutput $expected
} catch {
    Write-Error $_
    exit 1
}
