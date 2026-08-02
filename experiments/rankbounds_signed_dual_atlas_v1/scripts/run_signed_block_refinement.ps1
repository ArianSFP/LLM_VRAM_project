[CmdletBinding()]
param(
    [string]$InputRunId = "dual_pilot_k8",
    [string]$RunId = "signed_block_refinement"
)

$ErrorActionPreference = "Stop"
$workDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$repoRoot = (Resolve-Path (Join-Path $workDir "..\..")).Path
$sourceDir = Join-Path $repoRoot "experiments\rankbounds_token_certification_v1"
$modelPath = Join-Path $repoRoot "Qwen3.6-35B-A3B-Q8_0.gguf"
$pythonPath = Join-Path $repoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$tempRoot = Join-Path $workDir "tmp\signed_block_refinement"
New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $tempRoot "pycache"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPATH = Join-Path $workDir "src"
$env:TEMP = $tempRoot
$env:TMP = $tempRoot
$env:TMPDIR = $tempRoot
$env:OPENBLAS_NUM_THREADS = "1"

& $pythonPath -B (Join-Path $workDir "src\signed_block_study.py") `
    --work-dir $workDir `
    --source-dir $sourceDir `
    --model $modelPath `
    --input-run-id $InputRunId `
    --run-id $RunId `
    --block-widths "64,32,16,8,4,2,1" `
    --policies "largest_radius_contribution,deficit_reduction_per_byte,deficit_reduction_per_page,deficit_reduction_per_mac,oracle_lower_gain"
if ($LASTEXITCODE -ne 0) {
    throw "Signed-block refinement study failed with exit code $LASTEXITCODE"
}
