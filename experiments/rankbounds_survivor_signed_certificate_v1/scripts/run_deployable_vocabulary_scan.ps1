[CmdletBinding()]
param([switch]$SkipTests, [switch]$NoInvoke)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Pinned Python missing: $Python" }
$Arguments = @("-B", (Join-Path $WorkDir "src\stage_control.py"), "deployable_vocabulary_scan", "--work-dir", $WorkDir, "--python", $Python)
if ($SkipTests) { $Arguments += "--skip-tests" }
if ($NoInvoke) { $Arguments += "--no-invoke" }
$env:PYTHONDONTWRITEBYTECODE = "1"; $env:PYTHONHASHSEED = "0"
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Deployable vocabulary scan failed closed: $LASTEXITCODE" }
