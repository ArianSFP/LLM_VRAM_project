param(
    [string]$RunId = "dual_pilot_k8",
    [int]$MaximumK = 8,
    [string]$KValues = "2,8",
    [int]$BlockSize = 16,
    [int]$TrainLimit = -1,
    [int]$ValidationLimit = -1,
    [int]$AuditRowLimit = 16
)

$ErrorActionPreference = "Stop"
$workDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$repoRoot = (Resolve-Path (Join-Path $workDir "..\..")).Path
$sourceDir = Join-Path $repoRoot "experiments\rankbounds_token_certification_v1"
$modelPath = Join-Path $repoRoot "Qwen3.6-35B-A3B-Q8_0.gguf"
$pythonPath = Join-Path $repoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$tempRoot = Join-Path $workDir "tmp"

New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $tempRoot "pycache"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPATH = (Join-Path $workDir "src")
$env:TEMP = $tempRoot
$env:TMP = $tempRoot
$env:TMPDIR = $tempRoot
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

$arguments = @(
    "-B",
    (Join-Path $workDir "src\dual_pilot.py"),
    "--work-dir", $workDir,
    "--source-dir", $sourceDir,
    "--model", $modelPath,
    "--run-id", $RunId,
    "--maximum-k", "$MaximumK",
    "--k-values", $KValues,
    "--block-size", "$BlockSize",
    "--audit-row-limit", "$AuditRowLimit"
)
if ($TrainLimit -ge 0) {
    $arguments += @("--train-limit", "$TrainLimit")
}
if ($ValidationLimit -ge 0) {
    $arguments += @("--validation-limit", "$ValidationLimit")
}

& $pythonPath @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Signed-dual pilot failed with exit code $LASTEXITCODE"
}
