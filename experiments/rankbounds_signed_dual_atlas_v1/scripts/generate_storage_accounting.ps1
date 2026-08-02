[CmdletBinding()]
param(
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe",
    [string]$RunId = "storage_accounting"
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

& $Python -B (Join-Path $WorkDir "src\storage_study.py") `
    --work-dir $WorkDir `
    --run-id $RunId `
    --model-sha "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59" `
    --trace-sha "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"

if ($LASTEXITCODE -ne 0) {
    throw "Storage-accounting projection failed with exit code $LASTEXITCODE"
}
