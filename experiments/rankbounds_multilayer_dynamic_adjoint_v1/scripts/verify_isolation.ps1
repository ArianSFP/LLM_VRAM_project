[CmdletBinding()]
param([switch]$CaptureAfter)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$TaskTemp = Join-Path $WorkDir "tmp\isolation"
New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TaskTemp "pycache"
$env:TEMP = $TaskTemp
$env:TMP = $TaskTemp
if ($CaptureAfter) {
    & $Python -B (Join-Path $WorkDir "src\provenance.py") finalize --work-dir $WorkDir
    if ($LASTEXITCODE -ne 0) { throw "Implementation freeze failed: $LASTEXITCODE" }
    & $Python -B (Join-Path $WorkDir "src\provenance.py") after --work-dir $WorkDir
    if ($LASTEXITCODE -ne 0) { throw "After capture failed: $LASTEXITCODE" }
}
& $Python -B (Join-Path $WorkDir "src\provenance.py") verify --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) { throw "Isolation verification failed: $LASTEXITCODE" }
