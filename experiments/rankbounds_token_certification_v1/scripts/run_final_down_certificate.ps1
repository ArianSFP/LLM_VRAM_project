[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Remaining
)

$ErrorActionPreference = "Stop"
$workDir = Split-Path -Parent $PSScriptRoot
$repository = Split-Path -Parent (Split-Path -Parent $workDir)
$localPython = Join-Path $workDir ".venv\Scripts\python.exe"
$upstreamPython = Join-Path $repository "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$python = if ($env:RANKBOUNDS_PYTHON) {
    $env:RANKBOUNDS_PYTHON
} elseif (Test-Path -LiteralPath $localPython) {
    $localPython
} elseif (Test-Path -LiteralPath $upstreamPython) {
    $upstreamPython
} else {
    throw "No Python interpreter found. Set RANKBOUNDS_PYTHON."
}

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPATH = Join-Path $workDir "src"
& $python -m token_certification.cli final-down @Remaining
exit $LASTEXITCODE
