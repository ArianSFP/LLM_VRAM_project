param(
    [string]$RunId = 'genuine-vjp-authorization-20260802-01',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
try {
    Set-ExperimentEnvironment
    $runDir = Join-Path $script:WorkDir "runs\vjp_authorization\$RunId"
    $arguments = @(
        '-m', 'src.vjp_runner',
        '--gate-a0-artifact', (Join-Path $script:WorkDir 'runs\gate_a0\genuine-20260802-01\summary.json'),
        '--gate-a1-artifact', (Join-Path $script:WorkDir 'runs\gate_a1_genuine_post_diagnostic\summary.json'),
        '--cache-alignment-artifact', (Join-Path $script:WorkDir 'artifacts\cache_forward_alignment.json'),
        '--cache-authorization-artifact', (Join-Path $script:WorkDir 'artifacts\cache_forward_vjp_authorization.json'),
        '--run-directory', $runDir,
        '--run-id', $RunId
    )
    if ($Resume) {
        $arguments += '--resume'
    }
    Invoke-ExperimentPython -PythonArguments $arguments -ExpectedOutput (Join-Path $runDir 'summary.json')
} catch {
    Write-Error $_
    exit 1
}
