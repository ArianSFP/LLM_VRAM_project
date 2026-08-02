[CmdletBinding()]
param([switch]$FullModelHash)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$TaskTemp = Join-Path $WorkDir "tmp\bootstrap"
New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TaskTemp "pycache"
$env:TEMP = $TaskTemp
$env:TMP = $TaskTemp
$Arguments = @("-B", (Join-Path $WorkDir "src\provenance.py"), "before", "--work-dir", $WorkDir)
if ($FullModelHash) { $Arguments += "--full-model-hash" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Provenance bootstrap failed: $LASTEXITCODE" }
