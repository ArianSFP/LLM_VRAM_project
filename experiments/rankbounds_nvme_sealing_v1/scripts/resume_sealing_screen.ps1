<#
.SYNOPSIS
Resumes an existing out-of-core sealing pilot at atomic expert-group boundaries.

.DESCRIPTION
Loads the immutable resolved_config.json from an existing run below
WORK_DIR\runs and reconstructs the same `run-sealing-pilot` CLI invocation.
The pilot verifies the resolved configuration fingerprint and skips completed
layer/projection/expert groups. There is no loose "resume" flag and no model
hash bypass: scientific choices must be identical to the original run.

The fixed corpus split file is checked against the split_config recorded in the
run before Python is invoked. -MaxNewGroups is an operational checkpoint limit
only and does not change the scientific fingerprint.

.EXAMPLE
.\scripts\resume_sealing_screen.ps1 `
  -OutputDir .\runs\20260729T180000Z_sealing_screen
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [Nullable[int]]$MaxNewGroups = $null,

    [string]$SplitsPath =
        'C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_nvme_sealing_v1\config\corpus_splits.json',

    [string]$Python = ''
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ExpectedModelSha256 =
    'd1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59'
$ScriptDir = Split-Path -Parent $PSCommandPath
$WorkDir = [System.IO.Path]::GetFullPath((Join-Path $ScriptDir '..'))
$TraceRoot = [System.IO.Path]::GetFullPath((Join-Path $WorkDir 'traces'))
$RunRoot = [System.IO.Path]::GetFullPath((Join-Path $WorkDir 'runs'))
$SourceRoot = [System.IO.Path]::GetFullPath((Join-Path $WorkDir 'src'))
$TmpRoot = [System.IO.Path]::GetFullPath((Join-Path $WorkDir 'tmp'))

function Resolve-ExistingFile {
    param([string]$Path, [string]$Description)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$Description does not exist: $Path"
    }
    return [System.IO.Path]::GetFullPath(
        (Resolve-Path -LiteralPath $Path).Path
    )
}

function Assert-PathBelow {
    param([string]$Path, [string]$Root, [string]$Description)
    if (-not $Path.StartsWith(
        $Root.TrimEnd('\') + '\',
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "$Description must be below $Root, got: $Path"
    }
}

function Resolve-ExistingRunDirectory {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        throw "Run directory does not exist: $Path"
    }
    $FullPath = [System.IO.Path]::GetFullPath(
        (Resolve-Path -LiteralPath $Path).Path
    )
    Assert-PathBelow $FullPath $RunRoot 'Run directory'
    $Ancestor = $FullPath
    while (-not [string]::IsNullOrWhiteSpace($Ancestor)) {
        if (Test-Path -LiteralPath $Ancestor) {
            $Item = Get-Item -LiteralPath $Ancestor -Force
            if (($Item.Attributes -band
                [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Run ancestry contains a reparse point: $Ancestor"
            }
        }
        if ($Ancestor.Equals(
            $WorkDir,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
            break
        }
        $Next = Split-Path -Parent $Ancestor
        if ($Next -eq $Ancestor) { break }
        $Ancestor = $Next
    }
    return $FullPath
}

function Resolve-Python {
    param([string]$Candidate)
    if (-not [string]::IsNullOrWhiteSpace($Candidate)) {
        return Resolve-ExistingFile $Candidate 'Python executable'
    }
    $LocalPython = Join-Path $WorkDir '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $LocalPython -PathType Leaf) {
        return [System.IO.Path]::GetFullPath($LocalPython)
    }
    $Command = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($null -eq $Command) {
        $Command = Get-Command python -ErrorAction SilentlyContinue
    }
    if ($null -eq $Command) {
        throw 'Python was not found. Supply -Python with an existing executable.'
    }
    return [System.IO.Path]::GetFullPath($Command.Source)
}

function Assert-TraceManifest {
    param(
        [string]$Path,
        [string]$ExpectedCaptureMode,
        [string]$Description
    )
    $Resolved = Resolve-ExistingFile $Path $Description
    Assert-PathBelow $Resolved $TraceRoot $Description
    $Trace = Get-Content -LiteralPath $Resolved -Raw -Encoding UTF8 |
        ConvertFrom-Json
    if ([string]$Trace.format -ne 'rankbounds-qwen-trace-v2' -or
        [string]$Trace.capture_mode -ne $ExpectedCaptureMode -or
        -not [string]::Equals(
            [string]$Trace.model_sha256,
            $ExpectedModelSha256,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
        throw "$Description is not an authenticated $ExpectedCaptureMode trace."
    }
    return $Resolved
}

function Assert-SplitConfigMatches {
    param([object]$ResolvedConfig, [string]$Path)
    $Splits = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 |
        ConvertFrom-Json
    foreach ($Split in @('train', 'validation', 'test')) {
        if (-not ($Splits.PSObject.Properties.Name -contains $Split)) {
            throw "Split file is missing '$Split'."
        }
        $Recorded = @($ResolvedConfig.split_config.$Split |
            ForEach-Object { [string]$_ } | Sort-Object)
        $Current = @($Splits.$Split |
            ForEach-Object { [string]$_ } | Sort-Object)
        if (($Recorded -join "`n") -cne ($Current -join "`n")) {
            throw (
                "Current corpus split '$Split' differs from resolved_config.json."
            )
        }
    }
}

if ($null -ne $MaxNewGroups -and $MaxNewGroups -lt 0) {
    throw 'MaxNewGroups must be nonnegative.'
}
$ResolvedOutput = Resolve-ExistingRunDirectory $OutputDir
$ResolvedConfigPath = Resolve-ExistingFile (
    Join-Path $ResolvedOutput 'resolved_config.json'
) 'Resolved run configuration'
try {
    $Config = Get-Content -LiteralPath $ResolvedConfigPath -Raw -Encoding UTF8 |
        ConvertFrom-Json
} catch {
    throw "resolved_config.json is invalid: $($_.Exception.Message)"
}
if ([string]$Config.schema -ne
    'rankbounds-nvme-sealing-pilot-config-v1') {
    throw 'Run has an unsupported resolved configuration schema.'
}
if (-not [string]::Equals(
    [System.IO.Path]::GetFullPath([string]$Config.run_dir),
    $ResolvedOutput,
    [System.StringComparison]::OrdinalIgnoreCase
)) {
    throw 'resolved_config.json run_dir does not identify this run directory.'
}
if ([string]$Config.source_kind -ne 'genuine_qwen_activation' -or
    [string]$Config.evidence_grade -ne
        'genuine_activation_nvme_screening' -or
    -not [string]::Equals(
        [string]$Config.expected_model_sha256,
        $ExpectedModelSha256,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
    throw 'Refusing to resume a non-genuine or wrong-model run.'
}
if ([int]$Config.metadata_alignment -ne 64 -or
    [int]$Config.residual_row_alignment -ne 64) {
    throw (
        'This wrapper cannot reproduce non-default alignment choices; use the ' +
        'original exact CLI recorded by the run.'
    )
}

$ResolvedModel = Resolve-ExistingFile ([string]$Config.model_path) `
    'Authoritative GGUF'
$ResolvedManifest = Assert-TraceManifest (
    [string]$Config.compact_manifest
) 'compact' 'Compact trace manifest'
$ResolvedCalibration = Assert-TraceManifest (
    [string]$Config.calibration_manifest
) 'calibration_full' 'Calibration trace manifest'
$ResolvedCorpus = Resolve-ExistingFile ([string]$Config.corpus_path) `
    'Screening corpus'
Assert-PathBelow $ResolvedCorpus $WorkDir 'Corpus'
$ResolvedSplits = Resolve-ExistingFile $SplitsPath 'Corpus split config'
Assert-PathBelow $ResolvedSplits $WorkDir 'Corpus split config'
Assert-SplitConfigMatches $Config $ResolvedSplits
$ResolvedPython = Resolve-Python $Python

$WorkingSetGiB = [double]$Config.working_set_budget_bytes / 1GB
$MinimumAvailableGiB =
    [double]$Config.minimum_system_available_bytes / 1GB
$PythonArguments = @(
    '-B',
    '-m', 'rankbounds_nvme.cli',
    'run-sealing-pilot',
    '--model', $ResolvedModel,
    '--manifest', $ResolvedManifest,
    '--calibration-manifest', $ResolvedCalibration,
    '--corpus', $ResolvedCorpus,
    '--splits', $ResolvedSplits,
    '--output', $ResolvedOutput,
    '--ranks', (@($Config.ranks) -join ','),
    '--coefficient-precisions',
        (@($Config.coefficient_precisions) -join ','),
    '--basis-methods', (@($Config.basis_methods) -join ','),
    '--codecs', (@($Config.codecs) -join ','),
    '--target-dtype', [string]$Config.target_dtype,
    '--seed', [string]$Config.seed,
    '--residual-basis-sample-rows',
        [string]$Config.residual_basis_sample_rows,
    '--working-set-gib', $WorkingSetGiB.ToString(
        'R', [System.Globalization.CultureInfo]::InvariantCulture
    ),
    '--minimum-available-gib', $MinimumAvailableGiB.ToString(
        'R', [System.Globalization.CultureInfo]::InvariantCulture
    )
)
if ($null -ne $Config.maximum_page_faults_per_group) {
    $PythonArguments += @(
        '--maximum-page-faults-per-group',
        [string]$Config.maximum_page_faults_per_group
    )
}
if ($null -ne $MaxNewGroups) {
    $PythonArguments += @(
        '--max-new-groups',
        [string]$MaxNewGroups
    )
}

if (-not (Test-Path -LiteralPath $TmpRoot -PathType Container)) {
    New-Item -ItemType Directory -Path $TmpRoot | Out-Null
}
$SavedEnvironment = @{
    PYTHONPATH = $env:PYTHONPATH
    PYTHONDONTWRITEBYTECODE = $env:PYTHONDONTWRITEBYTECODE
    TEMP = $env:TEMP
    TMP = $env:TMP
    MPLCONFIGDIR = $env:MPLCONFIGDIR
    NUMBA_CACHE_DIR = $env:NUMBA_CACHE_DIR
}
try {
    $env:PYTHONPATH = $SourceRoot
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:TEMP = $TmpRoot
    $env:TMP = $TmpRoot
    $env:MPLCONFIGDIR = Join-Path $TmpRoot 'matplotlib'
    $env:NUMBA_CACHE_DIR = Join-Path $TmpRoot 'numba'

    Write-Host "Resuming sealing run at atomic group boundaries: $ResolvedOutput"
    & $ResolvedPython @PythonArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Sealing resume failed with exit code $LASTEXITCODE"
    }
} finally {
    foreach ($Name in $SavedEnvironment.Keys) {
        $Value = $SavedEnvironment[$Name]
        if ($null -eq $Value) {
            Remove-Item "Env:\$Name" -ErrorAction SilentlyContinue
        } else {
            Set-Item "Env:\$Name" -Value $Value
        }
    }
}

$SummaryPath = Join-Path $ResolvedOutput 'summary.json'
if (Test-Path -LiteralPath $SummaryPath -PathType Leaf) {
    Write-Host "Updated sealing checkpoint summary: $SummaryPath"
} else {
    Write-Warning "No summary.json was found after resume: $ResolvedOutput"
}
