[CmdletBinding()]
param(
    [switch]$UseExistingAfter,
    [switch]$AllowMissingAfter,
    [switch]$NoWrite
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PinnedPython = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $PinnedPython -PathType Leaf) { $PinnedPython } else { "python" }
if (-not $UseExistingAfter -and -not $AllowMissingAfter) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $WorkDir "scripts\bootstrap_workspace.ps1") -Phase after
    if ($LASTEXITCODE -ne 0) { throw "After-manifest capture failed: $LASTEXITCODE" }
}
$TempDir = Join-Path $WorkDir "tmp\verify_isolation"
[void](New-Item -ItemType Directory -Force -Path $TempDir)
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TempDir "pycache"
$env:TEMP = $TempDir
$env:TMP = $TempDir
$Arguments = @(
    "-B", (Join-Path $WorkDir "src\operational_control.py"), "verify-isolation",
    "--work-dir", $WorkDir
)
if ($AllowMissingAfter) { $Arguments += "--allow-missing-after" }
if (-not $NoWrite) { $Arguments += @("--output", (Join-Path $WorkDir "provenance\isolation_comparison.json")) }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Isolation verification failed closed: $LASTEXITCODE" }
