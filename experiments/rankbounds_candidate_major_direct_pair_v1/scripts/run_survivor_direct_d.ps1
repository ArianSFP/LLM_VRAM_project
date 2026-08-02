param(
    [string]$CoarseRunId = "validation",
    [string]$OutputRunId = ""
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Required WORK package Python environment is missing: $Python"
}
$Completion = Join-Path $WorkDir ("runs\{0}\checkpoints\run_complete.json" -f $CoarseRunId)
if (-not (Test-Path -LiteralPath $Completion -PathType Leaf)) {
    throw "Selected coarse run is not complete: $Completion"
}
$TmpDir = Join-Path $WorkDir "tmp"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TmpDir "pycache"
$env:TMP = $TmpDir
$env:TEMP = $TmpDir
$env:PYTHONPATH = Join-Path $WorkDir "src"
$Arguments = @(
    "-B",
    (Join-Path $WorkDir "src\genuine_survivor_cascade.py"),
    "--work-dir", $WorkDir,
    "--coarse-run-id", $CoarseRunId
)
if ($OutputRunId) {
    $Arguments += @("--output-run-id", $OutputRunId)
}
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Survivor direct-D cascade failed" }
