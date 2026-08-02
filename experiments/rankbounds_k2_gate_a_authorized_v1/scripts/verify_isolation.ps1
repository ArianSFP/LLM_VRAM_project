param([ValidateSet('before', 'after')][string]$Phase = 'after')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    $expected = Join-Path $script:WorkDir "provenance\source_$Phase.json"
    Invoke-ExperimentPython -PythonArguments @('-m', 'src.verify_inputs', '--phase', $Phase, '--hash-model') -ExpectedOutput $expected
} catch {
    Write-Error $_
    exit 1
}
