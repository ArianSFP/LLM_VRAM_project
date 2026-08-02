param(
    [string]$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path,
    [string]$Python = 'C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
)

$ErrorActionPreference = 'Stop'
$temporary = Join-Path $WorkDir 'tmp\reporting'
New-Item -ItemType Directory -Force -Path $temporary | Out-Null
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $temporary 'pycache'
$env:PYTHONHASHSEED = '0'
$env:TEMP = $temporary
$env:TMP = $temporary

& $Python -B (Join-Path $WorkDir 'src\reporting.py') --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) {
    throw "Report generation failed with exit code $LASTEXITCODE"
}
