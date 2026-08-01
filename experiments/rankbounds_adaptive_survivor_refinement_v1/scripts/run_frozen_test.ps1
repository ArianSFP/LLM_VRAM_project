[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PinnedPython = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $PinnedPython -PathType Leaf) { $PinnedPython } else { "python" }
$TempDir = Join-Path $WorkDir "tmp\frozen_test_control"
[void](New-Item -ItemType Directory -Force -Path $TempDir)
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TempDir "pycache"
$env:PYTHONHASHSEED = "0"
$env:TEMP = $TempDir
$env:TMP = $TempDir
& $Python -B (Join-Path $WorkDir "src\operational_control.py") run-frozen-test --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) { throw "Frozen test run failed or was blocked: $LASTEXITCODE" }
