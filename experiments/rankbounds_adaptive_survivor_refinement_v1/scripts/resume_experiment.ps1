[CmdletBinding()]
param([switch]$NoWrite)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PinnedPython = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $PinnedPython -PathType Leaf) { $PinnedPython } else { "python" }
$TempDir = Join-Path $WorkDir "tmp\resume"
[void](New-Item -ItemType Directory -Force -Path $TempDir)
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TempDir "pycache"
$env:TEMP = $TempDir
$env:TMP = $TempDir
$Arguments = @("-B", (Join-Path $WorkDir "src\operational_control.py"), "resume", "--work-dir", $WorkDir)
if (-not $NoWrite) { $Arguments += @("--output", (Join-Path $WorkDir "artifacts\resume_state.json")) }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Resume audit failed closed: $LASTEXITCODE" }
