param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')]
    [string]$RunId,

    [string]$WorkDir
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($WorkDir)) {
    $WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
$Node = Get-Command node -ErrorAction SilentlyContinue

if ($null -ne $Node) {
    $Cli = Join-Path $PSScriptRoot "generate_report_cli.mjs"
    & $Node.Source $Cli --work-dir $WorkDir --run-id $RunId
}
else {
    $ExperimentDir = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
    $RepoRoot = [IO.Path]::GetFullPath((Join-Path $ExperimentDir "..\.."))
    $PythonCandidates = @()
    if (-not [string]::IsNullOrWhiteSpace($env:RANKBOUNDS_PYTHON)) {
        $PythonCandidates += $env:RANKBOUNDS_PYTHON
    }
    $PythonCandidates += (Join-Path $ExperimentDir ".venv\Scripts\python.exe")
    $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $PythonCommand) {
        $PythonCandidates += $PythonCommand.Source
    }
    $PythonCandidates += (
        Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
    )
    $PythonExe = $null
    foreach ($Candidate in $PythonCandidates) {
        if (-not [string]::IsNullOrWhiteSpace($Candidate) -and
            (Test-Path -LiteralPath $Candidate -PathType Leaf)) {
            $PythonExe = [IO.Path]::GetFullPath($Candidate)
            break
        }
    }
    if ($null -eq $PythonExe) {
        throw "Neither Node.js nor Python 3.10+ is available. Set RANKBOUNDS_PYTHON."
    }

    $TempDir = Join-Path $WorkDir "tmp"
    New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONHASHSEED = "0"
    $env:PYTHONPYCACHEPREFIX = Join-Path $TempDir "pycache"
    $Fallback = Join-Path $ExperimentDir "src\reporting_fallback.py"
    & $PythonExe -B $Fallback generate-report --work-dir $WorkDir --run-id $RunId
}
if ($LASTEXITCODE -ne 0) {
    throw "Report generation failed with exit code $LASTEXITCODE"
}
