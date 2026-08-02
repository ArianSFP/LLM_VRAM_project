param([string]$RunId = "genuine-progressive-row-repair-20260802-01", [string]$BlockWidth = "32")

$ErrorActionPreference = "Stop"
$Runner = Join-Path $PSScriptRoot "run_k2_smoke.ps1"
& $Runner -RunId $RunId -BlockWidths $BlockWidth -NormEncodings "float32_upward"
if ($LASTEXITCODE -ne 0) { throw "Progressive D4/D6/Q8 repair failed closed with exit code $LASTEXITCODE" }
