[CmdletBinding()]
param([switch]$FullModelHash)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PinnedPython = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $PinnedPython -PathType Leaf) { $PinnedPython } else { "python" }
$TempDir = Join-Path $WorkDir "tmp\verify_inputs"
[void](New-Item -ItemType Directory -Force -Path $TempDir)
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TempDir "pycache"
$env:TEMP = $TempDir
$env:TMP = $TempDir
& $Python -B (Join-Path $WorkDir "src\input_verification.py") --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) { throw "Input provenance generation failed closed: $LASTEXITCODE" }
$Arguments = @(
    "-B", (Join-Path $WorkDir "src\operational_control.py"), "verify-inputs",
    "--work-dir", $WorkDir,
    "--output", (Join-Path $WorkDir "provenance\input_verification.json")
)
if ($FullModelHash) { $Arguments += "--full-model-hash" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Input verification failed closed: $LASTEXITCODE" }
