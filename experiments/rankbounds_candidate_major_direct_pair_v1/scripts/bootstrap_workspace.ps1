param(
    [ValidateSet("before", "after")]
    [string]$Phase = "before"
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TMP = Join-Path $WorkDir "tmp"
$env:TEMP = Join-Path $WorkDir "tmp"

& $Python -B (Join-Path $WorkDir "src\provenance.py") --work-dir $WorkDir --phase $Phase
if ($LASTEXITCODE -ne 0) {
    throw "Provenance capture failed with exit code $LASTEXITCODE"
}

