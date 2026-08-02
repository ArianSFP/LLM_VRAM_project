$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
Set-ExperimentEnvironment
Invoke-ExperimentPython -PythonArguments @(
    '-m', 'src.gate_a1_post_diagnostic'
) -ExpectedOutput (Join-Path $script:WorkDir 'runs\gate_a1_genuine_post_diagnostic\summary.json')
