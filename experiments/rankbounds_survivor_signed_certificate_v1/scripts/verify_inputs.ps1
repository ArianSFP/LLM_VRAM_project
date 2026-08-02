[CmdletBinding()]
param(
    [switch]$FullModelHash,
    [switch]$NoWrite
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PinnedPython = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $PinnedPython -PathType Leaf) { $PinnedPython } else { "python" }
$Program = Join-Path $WorkDir "src\operational_control.py"
$Arguments = @("-B", $Program, "verify-inputs", "--work-dir", $WorkDir)
if ($FullModelHash) { $Arguments += "--full-model-hash" }
if (-not $NoWrite) {
    $Arguments += @("--output", (Join-Path $WorkDir "provenance\input_verification.json"))
}
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHASHSEED = "0"
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Input verification failed closed: $LASTEXITCODE" }
