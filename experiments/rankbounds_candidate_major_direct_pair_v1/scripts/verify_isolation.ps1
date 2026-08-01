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
$Program = Join-Path $WorkDir "src\operational_control.py"

if (-not $UseExistingAfter -and -not $AllowMissingAfter) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $WorkDir "scripts\bootstrap_workspace.ps1") -Phase after
    if ($LASTEXITCODE -ne 0) { throw "After-manifest capture failed: $LASTEXITCODE" }
}

$Arguments = @("-B", $Program, "verify-isolation", "--work-dir", $WorkDir)
if ($AllowMissingAfter) { $Arguments += "--allow-missing-after" }
if (-not $NoWrite) {
    $Arguments += @("--output", (Join-Path $WorkDir "provenance\isolation_comparison.json"))
}
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TMP = Join-Path $WorkDir "tmp"
$env:TEMP = Join-Path $WorkDir "tmp"
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Isolation verification failed closed: $LASTEXITCODE" }
