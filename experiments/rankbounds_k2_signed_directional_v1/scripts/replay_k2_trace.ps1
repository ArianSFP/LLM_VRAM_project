[CmdletBinding(DefaultParameterSetName = 'Rows')]
param(
    [Parameter(Mandatory = $true)]
    [string]$CaptureDirectory,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string]$ManifestSha256,

    [Parameter(Mandatory = $true)]
    [string]$Model,

    [Parameter(Mandatory = $true)]
    [string]$OutputDirectory,

    [Parameter(Mandatory = $true)]
    [ValidateRange(0, [int]::MaxValue)]
    [int]$TokenPosition,

    [Parameter(Mandatory = $true, ParameterSetName = 'Rows')]
    [ValidateNotNullOrEmpty()]
    [int[]]$OutputRows,

    [Parameter(Mandatory = $true, ParameterSetName = 'AllRows')]
    [switch]$AllOutputRows,

    [ValidateRange(1, 4096)]
    [int]$RowsPerChunk = 128,

    [string]$Python
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Resolve-ExistingPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$LiteralPath,

        [Parameter(Mandatory = $true)]
        [ValidateSet('Container', 'Leaf')]
        [string]$Kind,

        [Parameter(Mandatory = $true)]
        [string]$Description
    )

    if (-not (Test-Path -LiteralPath $LiteralPath -PathType $Kind)) {
        throw "$Description was not found: $LiteralPath"
    }
    return (Resolve-Path -LiteralPath $LiteralPath).ProviderPath
}

function Assert-NoReparsePointsBelowRoot {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ResolvedRoot,

        [Parameter(Mandatory = $true)]
        [string]$ResolvedCandidate
    )

    $separator = [System.IO.Path]::DirectorySeparatorChar
    $root = $ResolvedRoot.TrimEnd('\', '/')
    $candidate = $ResolvedCandidate.TrimEnd('\', '/')
    $prefix = $root + $separator
    if (($candidate -ne $root) -and
        (-not $candidate.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase))) {
        throw 'OutputDirectory must have an existing parent below WORK_DIR\runs.'
    }

    $rootItem = Get-Item -LiteralPath $root -Force
    if (($rootItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw 'WORK_DIR\runs is a reparse point; refusing an ambiguous output boundary.'
    }

    if ($candidate -eq $root) {
        return
    }
    $relative = $candidate.Substring($prefix.Length)
    $cursor = $root
    foreach ($component in $relative.Split(@($separator), [StringSplitOptions]::RemoveEmptyEntries)) {
        $cursor = Join-Path $cursor $component
        $item = Get-Item -LiteralPath $cursor -Force
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "OutputDirectory parent traverses a reparse point: $cursor"
        }
    }
}

$scriptPath = (Resolve-Path -LiteralPath $MyInvocation.MyCommand.Path).ProviderPath
$scriptDir = Split-Path -Parent $scriptPath
$workDir = (Resolve-Path -LiteralPath (Split-Path -Parent $scriptDir)).ProviderPath
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $workDir '..\..')).ProviderPath
$runsRoot = Resolve-ExistingPath -LiteralPath (Join-Path $workDir 'runs') -Kind Container -Description 'WORK_DIR\runs'

# The output leaf must not exist. Its parent must already exist so every path
# component can be inspected before Python is allowed to create the run.
$outputLexical = [System.IO.Path]::GetFullPath($OutputDirectory).TrimEnd('\', '/')
$outputLeaf = Split-Path -Leaf $outputLexical
if ([string]::IsNullOrWhiteSpace($outputLeaf) -or $outputLeaf -in @('.', '..')) {
    throw 'OutputDirectory must name a new run-directory leaf.'
}
$outputParentLexical = Split-Path -Parent $outputLexical
$resolvedOutputParent = Resolve-ExistingPath -LiteralPath $outputParentLexical -Kind Container -Description 'OutputDirectory parent'
Assert-NoReparsePointsBelowRoot -ResolvedRoot $runsRoot -ResolvedCandidate $resolvedOutputParent
$resolvedOutput = Join-Path $resolvedOutputParent $outputLeaf
if ((Test-Path -LiteralPath $resolvedOutput) -or
    ($null -ne (Get-Item -LiteralPath $resolvedOutput -Force -ErrorAction SilentlyContinue))) {
    throw "OutputDirectory already exists; refusing overwrite: $resolvedOutput"
}

$resolvedCapture = Resolve-ExistingPath -LiteralPath $CaptureDirectory -Kind Container -Description 'Authenticated capture directory'
$resolvedModel = Resolve-ExistingPath -LiteralPath $Model -Kind Leaf -Description 'Authoritative GGUF'

if ($PSCmdlet.ParameterSetName -eq 'Rows') {
    if ($OutputRows.Count -ne (@($OutputRows | Select-Object -Unique)).Count) {
        throw 'OutputRows contains duplicates.'
    }
    if (@($OutputRows | Where-Object { $_ -lt 0 -or $_ -ge 248320 }).Count -ne 0) {
        throw 'OutputRows contains a row outside [0, 248320).'
    }
}

if (-not $Python) {
    $preferredPython = Join-Path $repoRoot 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $preferredPython -PathType Leaf) {
        $Python = $preferredPython
    }
    else {
        $pythonCommand = Get-Command python -CommandType Application -ErrorAction SilentlyContinue
        if (-not $pythonCommand) {
            throw 'Python was not found. Pass -Python with an explicit interpreter path.'
        }
        $Python = $pythonCommand.Source
    }
}
elseif (Test-Path -LiteralPath $Python -PathType Leaf) {
    $Python = (Resolve-Path -LiteralPath $Python).ProviderPath
}
else {
    $pythonCommand = Get-Command $Python -CommandType Application -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python interpreter was not found: $Python"
    }
    $Python = $pythonCommand.Source
}

$program = Join-Path $workDir 'src\genuine_two_layer_replay.py'
if (-not (Test-Path -LiteralPath $program -PathType Leaf)) {
    throw "Genuine replay driver was not found: $program"
}

$runTemp = Join-Path $workDir 'tmp\genuine_two_layer_replay'
$runCache = Join-Path $workDir 'tmp\genuine_two_layer_replay_cache'
New-Item -ItemType Directory -Force -Path $runTemp, $runCache | Out-Null
$environmentNames = @(
    'PYTHONDONTWRITEBYTECODE',
    'PYTHONPYCACHEPREFIX',
    'XDG_CACHE_HOME',
    'NUMBA_CACHE_DIR',
    'TEMP',
    'TMP',
    'TMPDIR'
)
$savedEnvironment = @{}
foreach ($name in $environmentNames) {
    $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
$savedLocation = Get-Location

try {
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONPYCACHEPREFIX = Join-Path $runCache 'pycache'
    $env:XDG_CACHE_HOME = $runCache
    $env:NUMBA_CACHE_DIR = Join-Path $runCache 'numba'
    $env:TEMP = $runTemp
    $env:TMP = $runTemp
    $env:TMPDIR = $runTemp
    Set-Location -LiteralPath $workDir

    $arguments = @(
        '-B',
        '-m', 'src.genuine_two_layer_replay',
        '--capture-directory', $resolvedCapture,
        '--manifest-sha256', $ManifestSha256.ToLowerInvariant(),
        '--model', $resolvedModel,
        '--output-directory', $resolvedOutput,
        '--token-position', $TokenPosition.ToString([Globalization.CultureInfo]::InvariantCulture),
        '--rows-per-chunk', $RowsPerChunk.ToString([Globalization.CultureInfo]::InvariantCulture)
    )
    if ($PSCmdlet.ParameterSetName -eq 'AllRows') {
        $arguments += '--all-output-rows'
    }
    else {
        $rowArgument = ($OutputRows | ForEach-Object { $_.ToString([Globalization.CultureInfo]::InvariantCulture) }) -join ','
        $arguments += @('--output-rows', $rowArgument)
    }

    & $Python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Genuine two-layer replay failed closed (exit $LASTEXITCODE). Inspect the exact ordinal in the Python error before recapture or implementation changes."
    }
}
finally {
    Set-Location -LiteralPath $savedLocation
    foreach ($name in $environmentNames) {
        $value = $savedEnvironment[$name]
        if ($null -eq $value) {
            Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue
        }
        else {
            Set-Item -Path "Env:$name" -Value $value
        }
    }
}
