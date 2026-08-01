param([ValidateSet("pilot_a", "pilot_b", "validation")][string]$Stage = "pilot_a")
$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
switch ($Stage) {
    "pilot_a" { & (Join-Path $PSScriptRoot "run_one_token_pilot.ps1") }
    "pilot_b" { & (Join-Path $PSScriptRoot "run_four_token_pilot.ps1") }
    "validation" { & (Join-Path $PSScriptRoot "run_full_vocabulary_bounds.ps1") }
}
if ($LASTEXITCODE -ne 0) { throw "Candidate-major metadata stage failed" }

