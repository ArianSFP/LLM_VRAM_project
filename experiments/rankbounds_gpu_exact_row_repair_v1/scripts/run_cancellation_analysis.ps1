param([string]$RunId = "genuine-cancellation-analysis-20260802-01", [string]$BlockWidth = "32")

$ErrorActionPreference = "Stop"
$Runner = Join-Path $PSScriptRoot "run_k2_smoke.ps1"
& $Runner -RunId $RunId -BlockWidths $BlockWidth -NormEncodings "float64_reference"
if ($LASTEXITCODE -ne 0) { throw "Cancellation analysis failed closed with exit code $LASTEXITCODE" }
