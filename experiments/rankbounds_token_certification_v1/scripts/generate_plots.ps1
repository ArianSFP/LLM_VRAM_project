param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')]
    [string]$RunId,

    [string]$PythonExecutable =
        'C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RunDir = Join-Path $WorkDir "runs\$RunId"
if (-not (Test-Path -LiteralPath $RunDir -PathType Container)) {
    throw "Run directory does not exist: $RunDir"
}
if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    throw "Python executable does not exist: $PythonExecutable"
}
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
& $PythonExecutable -B (Join-Path $PSScriptRoot "generate_plots.py") `
    --run-dir $RunDir
if ($LASTEXITCODE -ne 0) {
    throw "Plot generation failed with exit code $LASTEXITCODE"
}
