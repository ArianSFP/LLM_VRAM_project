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
$Program = Join-Path $WorkDir "src\operational_control.py"
$ResolvedSelection = (Resolve-Path -LiteralPath $Selection).Path
$Arguments = @("-B", $Program, "freeze", "--work-dir", $WorkDir, "--selection", $ResolvedSelection)
if ($AuthorizeTest) { $Arguments += "--authorize" }
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHASHSEED = "0"
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Operating-point freeze failed closed: $LASTEXITCODE" }
