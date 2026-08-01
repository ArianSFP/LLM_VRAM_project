[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Selection,
    [switch]$AuthorizeTest
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PinnedPython = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $PinnedPython -PathType Leaf) { $PinnedPython } else { "python" }
$TempDir = Join-Path $WorkDir "tmp\freeze"
[void](New-Item -ItemType Directory -Force -Path $TempDir)
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TempDir "pycache"
$env:PYTHONHASHSEED = "0"
$env:TEMP = $TempDir
$env:TMP = $TempDir
$ResolvedSelection = (Resolve-Path -LiteralPath $Selection).Path
$Arguments = @(
    "-B", (Join-Path $WorkDir "src\operational_control.py"), "freeze",
    "--work-dir", $WorkDir, "--selection", $ResolvedSelection
)
if ($AuthorizeTest) { $Arguments += "--authorize" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Operating-point freeze failed closed: $LASTEXITCODE" }
