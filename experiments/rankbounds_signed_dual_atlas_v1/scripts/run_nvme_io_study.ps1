[CmdletBinding()]
param(
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe",
    [string]$RunId = "nvme_io",
    [int]$TokenLimit = 8
)

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$TempRoot = Join-Path $WorkDir "tmp"
New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TempRoot "pycache"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPATH = Join-Path $WorkDir "src"
$env:TEMP = $TempRoot
$env:TMP = $TempRoot
$env:TMPDIR = $TempRoot

& $Python -B (Join-Path $WorkDir "src\nvme_io_study.py") `
    --work-dir $WorkDir `
    --run-id $RunId `
    --token-limit $TokenLimit

if ($LASTEXITCODE -ne 0) {
    throw "NVMe I/O microbenchmark failed closed with exit code $LASTEXITCODE"
}
