param([string]$RunId = "genuine-block-width-sweep-20260802-01")

$ErrorActionPreference = "Stop"
$Runner = Join-Path $PSScriptRoot "run_k2_smoke.ps1"
& $Runner -RunId $RunId -BlockWidths "512,256,128,64,32,16,8,4,2,1" -NormEncodings "float64_reference,float32_upward,float16_upward"
if ($LASTEXITCODE -ne 0) { throw "Block-width sweep failed closed with exit code $LASTEXITCODE" }
