param(
    [switch]$ContractOnly
)

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$ConfigPath = Join-Path $WorkDir "config\gpu_poc.json"
$Config = Get-Content -LiteralPath $ConfigPath -Raw | ConvertFrom-Json

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = Join-Path $WorkDir "tmp"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Pinned repository Python was not found at $Python"
}

if ($ContractOnly) {
    & $Python -B (Join-Path $WorkDir "src\gpu_execution_model.py") --output (Join-Path $WorkDir "artifacts\gpu_execution_model.json")
    if ($LASTEXITCODE -ne 0) {
        throw "GPU execution contract audit failed with exit code $LASTEXITCODE"
    }
    exit 0
}

if (-not $Config.enabled) {
    throw "GPU POC is fail-closed: config/gpu_poc.json is disabled pending offline gates. Use -ContractOnly to emit the audited execution model."
}

throw "GPU POC was enabled without a frozen compiled implementation. This is a blocking configuration error."

