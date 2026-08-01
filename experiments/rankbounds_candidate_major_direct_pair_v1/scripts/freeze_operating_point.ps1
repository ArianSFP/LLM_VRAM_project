[CmdletBinding()]
param(
    [string]$Selection = "",
    [switch]$AuthorizeTest
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PinnedPython = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $PinnedPython -PathType Leaf) { $PinnedPython } else { "python" }
$Program = Join-Path $WorkDir "src\operational_control.py"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TMP = Join-Path $WorkDir "tmp"
$env:TEMP = Join-Path $WorkDir "tmp"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $WorkDir "scripts\verify_isolation.ps1") -UseExistingAfter -NoWrite
if ($LASTEXITCODE -ne 0) { throw "Final isolation verification failed: $LASTEXITCODE" }

if (-not $Selection) {
    $Selection = Join-Path $WorkDir "config\validation_operating_point.json"
    & $Python -B (Join-Path $WorkDir "src\freeze_selection.py") `
        --work-dir $WorkDir `
        --output $Selection
    if ($LASTEXITCODE -ne 0) { throw "Validation selection derivation failed closed: $LASTEXITCODE" }
}
$ResolvedSelection = (Resolve-Path -LiteralPath $Selection).Path

$Arguments = @("-B", $Program, "freeze", "--work-dir", $WorkDir, "--selection", $ResolvedSelection)
if ($AuthorizeTest) { $Arguments += "--authorize" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Operating-point freeze failed closed: $LASTEXITCODE" }
