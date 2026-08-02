param(
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$workDir = Split-Path -Parent $PSScriptRoot
$runNames = @(
    "baseline_reproduction", "gap_decomposition", "basis_screen",
    "blockwise_screen", "svd_generator_screen", "affine_core_screen",
    "frozen_test"
)
foreach ($directory in @(
    "config", "provenance", "src", "tests", "scripts", "artifacts",
    "runs", "plots", "tmp", "vendor"
)) {
    New-Item -ItemType Directory -Path (Join-Path $workDir $directory) -Force | Out-Null
}
foreach ($run in $runNames) {
    foreach ($child in @("tables", "plots", "checkpoints", "logs", "failures")) {
        New-Item -ItemType Directory -Path (Join-Path $workDir "runs\$run\$child") -Force | Out-Null
    }
}
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $workDir "tmp\pycache"
& $Python (Join-Path $workDir "src\report_generator.py") --work-dir $workDir
exit $LASTEXITCODE

