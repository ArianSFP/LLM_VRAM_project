[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PinnedPython = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $PinnedPython -PathType Leaf) { $PinnedPython } else { "python" }
$Program = Join-Path $WorkDir "src\final_reporting.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHASHSEED = "0"
& $Python -B $Program --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) { throw "Final reporting failed closed: $LASTEXITCODE" }
