<#
.SYNOPSIS
Starts a new genuine-activation, out-of-core sealing pilot.

.DESCRIPTION
Invokes `python -m rankbounds_nvme.cli run-sealing-pilot` with an authenticated
compact rankbounds-qwen-trace-v2 manifest and calibration_full manifest. The
new run directory must be below WORK_DIR\runs. The Python pilot independently
hashes the complete authoritative GGUF, enforces the sequence split, processes
one layer/projection/expert group at a time, and atomically checkpoints groups.

This wrapper scopes PYTHONPATH, Python bytecode/cache, and temporary paths to
WORK_DIR for the child process. It does not offer any model-hash bypass.

.EXAMPLE
.\scripts\run_sealing_screen.ps1 `
  -Manifest .\traces\compact\manifest.json `
  -CalibrationManifest .\traces\calibration_full\manifest.json `
  -OutputDir .\runs\20260729T180000Z_sealing_screen
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Manifest,

    [Parameter(Mandatory = $true)]
    [string]$CalibrationManifest,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string]$ModelPath =
        'C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf',

    [string]$CorpusPath =
        'C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_nvme_sealing_v1\corpus\screening_sequences.jsonl',

    [string]$SplitsPath =
        'C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_nvme_sealing_v1\config\corpus_splits.json',

    [int[]]$Ranks = @(0, 4, 8, 16, 32, 64),

    [int[]]$CoefficientPrecisions = @(64, 16),

    [string[]]$BasisMethods = @(
        'activation_pca',
        'residual_svd',
        'joint_greedy',
        'random_control'
    ),

    [string[]]$Codecs = @('high2_centered'),

    [ValidateSet('float16', 'float32')]
    [string]$TargetDtype = 'float32',

    [int]$Seed = 20260729,

    [ValidateRange(1, 4096)]
    [int]$ResidualBasisSampleRows = 64,

    [ValidateRange(1.0, 22.0)]
    [double]$WorkingSetGiB = 22.0,

    [ValidateRange(0.0, 31.0)]
    [double]$MinimumAvailableGiB = 6.0,

    [Nullable[long]]$MaximumPageFaultsPerGroup = $null,

    [Nullable[int]]$MaxNewGroups = $null,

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

function Resolve-NewRunDirectory {
    param([string]$Path)
    $FullPath = [System.IO.Path]::GetFullPath($Path)
    Assert-PathBelow $FullPath $RunRoot 'Run output'
    if (Test-Path -LiteralPath $FullPath) {
        throw (
            'Initial sealing output must be a new immutable run directory; ' +
            "path already exists: $FullPath. Use resume_sealing_screen.ps1 " +
            'for an existing run.'
        )
    }
    $Ancestor = Split-Path -Parent $FullPath
    while (-not [string]::IsNullOrWhiteSpace($Ancestor)) {
        if (Test-Path -LiteralPath $Ancestor) {
            $Item = Get-Item -LiteralPath $Ancestor -Force
            if (($Item.Attributes -band
                [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Run output ancestry contains a reparse point: $Ancestor"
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
    try {
        $Trace = Get-Content -LiteralPath $Resolved -Raw -Encoding UTF8 |
            ConvertFrom-Json
    } catch {
        throw "$Description is not valid JSON: $($_.Exception.Message)"
    }
    if ([string]$Trace.format -ne 'rankbounds-qwen-trace-v2' -or
        [string]$Trace.capture_mode -ne $ExpectedCaptureMode -or
        -not [string]::Equals(
            [string]$Trace.model_sha256,
            $ExpectedModelSha256,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
        throw (
            "$Description must be a $ExpectedCaptureMode " +
            'rankbounds-qwen-trace-v2 manifest for the authoritative model.'
        )
    }
    return $Resolved
}

function Assert-IntegerChoices {
    param(
        [int[]]$Values,
        [int[]]$Allowed,
        [string]$Description
    )
    if ($Values.Count -eq 0) {
        throw "$Description cannot be empty."
    }
    if (@($Values | Sort-Object -Unique).Count -ne $Values.Count) {
        throw "$Description cannot contain duplicates."
    }
    foreach ($Value in $Values) {
        if ($Allowed -notcontains $Value) {
            throw "$Description contains unsupported value $Value."
        }
    }
}

function Assert-StringChoices {
    param(
        [string[]]$Values,
        [string[]]$Allowed,
        [string]$Description
    )
    if ($Values.Count -eq 0) {
        throw "$Description cannot be empty."
    }
    if (@($Values | Sort-Object -Unique).Count -ne $Values.Count) {
        throw "$Description cannot contain duplicates."
    }
    foreach ($Value in $Values) {
        if ($Allowed -notcontains $Value) {
            throw "$Description contains unsupported value '$Value'."
        }
    }
}

Assert-IntegerChoices $Ranks @(0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512) `
    'Ranks'
Assert-IntegerChoices $CoefficientPrecisions @(4, 8, 16, 32, 64) `
    'CoefficientPrecisions'
Assert-StringChoices $BasisMethods @(
    'activation_pca',
    'residual_svd',
    'joint_greedy',
    'random_control'
) 'BasisMethods'
Assert-StringChoices $Codecs @(
    'high2_centered',
    'four_level_exact_residual',
    'high2_trunc'
) 'Codecs'
if ($null -ne $MaximumPageFaultsPerGroup -and
    $MaximumPageFaultsPerGroup -lt 0) {
    throw 'MaximumPageFaultsPerGroup must be nonnegative.'
}
if ($null -ne $MaxNewGroups -and $MaxNewGroups -lt 0) {
    throw 'MaxNewGroups must be nonnegative.'
}

$ResolvedModel = Resolve-ExistingFile $ModelPath 'Authoritative GGUF'
$ResolvedManifest = Assert-TraceManifest $Manifest 'compact' `
    'Compact trace manifest'
$ResolvedCalibration = Assert-TraceManifest $CalibrationManifest `
    'calibration_full' 'Calibration trace manifest'
$ResolvedCorpus = Resolve-ExistingFile $CorpusPath 'Screening corpus'
$ResolvedSplits = Resolve-ExistingFile $SplitsPath 'Corpus split config'
Assert-PathBelow $ResolvedCorpus $WorkDir 'Corpus'
Assert-PathBelow $ResolvedSplits $WorkDir 'Corpus split config'
$ResolvedOutput = Resolve-NewRunDirectory $OutputDir
$ResolvedPython = Resolve-Python $Python

if (-not (Test-Path -LiteralPath $TmpRoot -PathType Container)) {
    New-Item -ItemType Directory -Path $TmpRoot | Out-Null
}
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
    '--ranks', ($Ranks -join ','),
    '--coefficient-precisions', ($CoefficientPrecisions -join ','),
    '--basis-methods', ($BasisMethods -join ','),
    '--codecs', ($Codecs -join ','),
    '--target-dtype', $TargetDtype,
    '--seed', [string]$Seed,
    '--residual-basis-sample-rows',
        [string]$ResidualBasisSampleRows,
    '--working-set-gib', $WorkingSetGiB.ToString(
        'R', [System.Globalization.CultureInfo]::InvariantCulture
    ),
    '--minimum-available-gib', $MinimumAvailableGiB.ToString(
        'R', [System.Globalization.CultureInfo]::InvariantCulture
    )
)
if ($null -ne $MaximumPageFaultsPerGroup) {
    $PythonArguments += @(
        '--maximum-page-faults-per-group',
        [string]$MaximumPageFaultsPerGroup
    )
}
if ($null -ne $MaxNewGroups) {
    $PythonArguments += @(
        '--max-new-groups',
        [string]$MaxNewGroups
    )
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

    Write-Host "Starting immutable sealing run: $ResolvedOutput"
    & $ResolvedPython @PythonArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Sealing pilot failed with exit code $LASTEXITCODE"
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
    Write-Host "Sealing checkpoint summary: $SummaryPath"
} else {
    Write-Warning (
        'The command returned successfully without summary.json; inspect the ' +
        "run logs and checkpoints in $ResolvedOutput."
    )
}
