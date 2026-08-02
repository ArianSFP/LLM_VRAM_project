[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InputManifest,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string]$InputManifestSha256,

    [Parameter(Mandatory = $true)]
    [string]$OutputDirectory,

    [string]$Python
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$workDir = Split-Path -Parent $scriptDir
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $workDir '..\..'))
$runsRoot = [System.IO.Path]::GetFullPath((Join-Path $workDir 'runs'))
$resolvedOutput = [System.IO.Path]::GetFullPath($OutputDirectory)
$runsPrefix = $runsRoot.TrimEnd('\') + '\'
if (-not $resolvedOutput.StartsWith($runsPrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'OutputDirectory must be a new run directory below WORK_DIR\runs.'
}
if (Test-Path -LiteralPath $resolvedOutput) {
    throw "OutputDirectory already exists; refusing overwrite: $resolvedOutput"
}

$resolvedManifest = [System.IO.Path]::GetFullPath($InputManifest)
if (-not (Test-Path -LiteralPath $resolvedManifest -PathType Leaf)) {
    throw "Authenticated K=2 oracle input manifest was not found: $resolvedManifest"
}

if (-not $Python) {
    $preferredPython = Join-Path $repoRoot 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $preferredPython -PathType Leaf) {
        $Python = $preferredPython
    }
    else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pythonCommand) {
            throw 'Python was not found. Pass -Python with an explicit interpreter path.'
        }
        $Python = $pythonCommand.Source
    }
}

$program = Join-Path $workDir 'src\k2_down_oracle.py'
$config = Join-Path $workDir 'config\k2_oracle.json'
foreach ($path in @($program, $config)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required K=2 oracle file was not found: $path"
    }
}

$runTemp = Join-Path $workDir 'tmp\k2_down_oracle'
New-Item -ItemType Directory -Force -Path $runTemp | Out-Null
$savedEnvironment = @{
    PYTHONDONTWRITEBYTECODE = $env:PYTHONDONTWRITEBYTECODE
    PYTHONPYCACHEPREFIX = $env:PYTHONPYCACHEPREFIX
    TEMP = $env:TEMP
    TMP = $env:TMP
    TMPDIR = $env:TMPDIR
}

try {
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONPYCACHEPREFIX = Join-Path $runTemp 'pycache'
    $env:TEMP = $runTemp
    $env:TMP = $runTemp
    $env:TMPDIR = $runTemp

    & $Python -B $program `
        --config $config `
        --input-manifest $resolvedManifest `
        --input-manifest-sha256 $InputManifestSha256.ToLowerInvariant() `
        --output-directory $resolvedOutput
    if ($LASTEXITCODE -ne 0) {
        throw "Grade-B1 K=2 down-only oracle failed or its configured gate did not pass (exit $LASTEXITCODE)."
    }
}
finally {
    foreach ($name in $savedEnvironment.Keys) {
        $value = $savedEnvironment[$name]
        if ($null -eq $value) {
            Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue
        }
        else {
            Set-Item -Path "Env:$name" -Value $value
        }
    }
}

