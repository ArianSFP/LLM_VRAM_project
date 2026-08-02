param(
    [string]$WorkDir = (Split-Path -Parent $PSScriptRoot)
)
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "run_all_fixed_widths.ps1") -WorkDir $WorkDir
& (Join-Path $PSScriptRoot "run_hierarchical_refinement.ps1") -WorkDir $WorkDir
& (Join-Path $PSScriptRoot "run_oracle_policy.ps1") -WorkDir $WorkDir
& (Join-Path $PSScriptRoot "train_deployable_policy.ps1") -WorkDir $WorkDir
$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
& $Python -B (Join-Path $WorkDir "src\proof_cascade.py") --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) { throw "combined proof-cascade selection failed: $LASTEXITCODE" }
