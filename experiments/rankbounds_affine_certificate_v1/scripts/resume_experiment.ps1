param(
    [switch]$AllowFrozenTest,
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$workDir = Split-Path -Parent $PSScriptRoot

function Run-Stage([string]$Name, [string]$Script) {
    $summary = Join-Path $workDir "runs\$Name\summary.json"
    if (Test-Path -LiteralPath $summary -PathType Leaf) {
        try {
            $state = (Get-Content -LiteralPath $summary -Raw | ConvertFrom-Json).status
            if ($state -in @("complete", "pass")) {
                Write-Host "resume: $Name already $state"
                return
            }
        } catch {
            Write-Host "resume: $Name summary is unreadable; rerunning"
        }
    }
    & (Join-Path $PSScriptRoot $Script) -Python $Python
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Run-Stage "baseline_reproduction" "reproduce_baseline.ps1"
Run-Stage "gap_decomposition" "run_gap_decomposition.ps1"
Run-Stage "basis_screen" "run_basis_screen.ps1"
Run-Stage "blockwise_screen" "run_blockwise_screen.ps1"
Run-Stage "svd_generator_screen" "run_svd_generator_screen.ps1"
Run-Stage "affine_core_screen" "run_affine_core_screen.ps1"

& (Join-Path $PSScriptRoot "freeze_operating_point.ps1") -Python $Python -WriteBlockedFreeze
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($AllowFrozenTest) {
    & (Join-Path $PSScriptRoot "run_frozen_test.ps1") -Python $Python
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& (Join-Path $PSScriptRoot "generate_report.ps1") -Python $Python
exit $LASTEXITCODE
