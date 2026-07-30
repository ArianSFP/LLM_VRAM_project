param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')]
    [string]$RunId,

    [string]$ExpectedConfigSha256,
    [string]$ExpectedInputSha256,
    [string]$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
)

$ErrorActionPreference = "Stop"
$Arguments = @("--work-dir", $WorkDir, "--run-id", $RunId)

if ($ExpectedConfigSha256) {
    if ($ExpectedConfigSha256 -notmatch '^[0-9a-f]{64}$') {
        throw "ExpectedConfigSha256 must be a lowercase 64-character SHA-256"
    }
    $Arguments += @("--expected-config-sha256", $ExpectedConfigSha256)
}
if ($ExpectedInputSha256) {
    if ($ExpectedInputSha256 -notmatch '^[0-9a-f]{64}$') {
        throw "ExpectedInputSha256 must be a lowercase 64-character SHA-256"
    }
    $Arguments += @("--expected-input-sha256", $ExpectedInputSha256)
}

$Node = Get-Command node -ErrorAction SilentlyContinue
if ($null -ne $Node) {
    $Cli = Join-Path $PSScriptRoot "resume_experiment_cli.mjs"
    & $Node.Source $Cli @Arguments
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
    & $PythonExe -B $Fallback resume @Arguments
}
if ($LASTEXITCODE -ne 0) {
    throw "Resume validation failed with exit code $LASTEXITCODE"
}
