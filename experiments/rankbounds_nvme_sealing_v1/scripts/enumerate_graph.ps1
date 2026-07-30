<#
.SYNOPSIS
Runs the one-sequence, one-committed-token graph-enumeration stage.

.DESCRIPTION
This wrapper only invokes the isolated llama-ranktrace executable. It requires
a brand-new output directory below WORK_DIR\traces, selects a corpus record by
an exact sequence_id comparison, and passes the authoritative model SHA-256 to
the backend. The backend itself fixes CPU-only inference, read-only mmap,
mlock=false, warmup=false, batch=1, and ubatch=1.

Enumeration deliberately supplies no --capture argument: cb_eval logs graph
metadata but returns false, so enumeration does not force tensor copies.

.PARAMETER OutputDir
A new directory below WORK_DIR\traces. Existing paths, including empty
directories, are rejected to preserve immutable capture outputs.

.PARAMETER SequenceId
An exact sequence_id from corpus\screening_sequences.jsonl.

.EXAMPLE
.\scripts\enumerate_graph.ps1 `
  -OutputDir .\traces\raw\stage_a_prose_train_01 `
  -SequenceId prose_train_01
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string]$SequenceId = 'prose_train_01',

    [string]$ModelPath =
        'C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf',

    [string]$CorpusPath =
        'C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_nvme_sealing_v1\corpus\screening_sequences.jsonl',

    [string]$Executable = '',

    [ValidateRange(1, 64)]
    [int]$Threads = 6,

    [ValidateRange(1, 1048576)]
    [int]$ContextSize = 256,

    [ValidateRange(1, [long]::MaxValue)]
    [long]$MinimumSystemAvailableBytes = 6442450944
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ExpectedModelSha256 =
    'd1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59'
$ScriptDir = Split-Path -Parent $PSCommandPath
$WorkDir = [System.IO.Path]::GetFullPath((Join-Path $ScriptDir '..'))
$TraceRoot = [System.IO.Path]::GetFullPath((Join-Path $WorkDir 'traces'))
$BuildRoot = [System.IO.Path]::GetFullPath(
    (Join-Path $WorkDir 'build\llama-ranktrace')
)

function Resolve-ExistingFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Description
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$Description does not exist: $Path"
    }
    return [System.IO.Path]::GetFullPath(
        (Resolve-Path -LiteralPath $Path).Path
    )
}

function Assert-PathBelow {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Description
    )
    $RootPrefix = $Root.TrimEnd('\') + '\'
    if (-not $Path.StartsWith(
        $RootPrefix,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "$Description must be below $Root, got: $Path"
    }
}

function Resolve-NewTraceDirectory {
    param([Parameter(Mandatory = $true)][string]$Path)
    $FullPath = [System.IO.Path]::GetFullPath($Path)
    Assert-PathBelow -Path $FullPath -Root $TraceRoot `
        -Description 'Output directory'
    if (Test-Path -LiteralPath $FullPath) {
        throw (
            'Immutable capture policy requires a new output directory; ' +
            "the path already exists: $FullPath"
        )
    }
    $Ancestor = Split-Path -Parent $FullPath
    while (-not [string]::IsNullOrWhiteSpace($Ancestor)) {
        if (Test-Path -LiteralPath $Ancestor) {
            $Item = Get-Item -LiteralPath $Ancestor -Force
            if (($Item.Attributes -band
                [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Output ancestry contains a reparse point: $Ancestor"
            }
        }
        if ($Ancestor.Equals(
            $WorkDir,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
            break
        }
        $Next = Split-Path -Parent $Ancestor
        if ($Next -eq $Ancestor) {
            break
        }
        $Ancestor = $Next
    }
    return $FullPath
}

function Resolve-TraceExecutable {
    param([string]$Candidate)
    if (-not [string]::IsNullOrWhiteSpace($Candidate)) {
        $Resolved = Resolve-ExistingFile -Path $Candidate `
            -Description 'llama-ranktrace executable'
    } else {
        if (-not (Test-Path -LiteralPath $BuildRoot -PathType Container)) {
            throw (
                "Trace build directory is missing: $BuildRoot. Run " +
                '.\scripts\build_trace_backend.ps1 first.'
            )
        }
        $Matches = @(
            Get-ChildItem -LiteralPath $BuildRoot -Recurse -File |
                Where-Object { $_.Name -eq 'llama-ranktrace.exe' }
        )
        if ($Matches.Count -ne 1) {
            throw (
                'Expected exactly one llama-ranktrace.exe under the isolated ' +
                "build directory, found $($Matches.Count). Supply -Executable."
            )
        }
        $Resolved = $Matches[0].FullName
    }
    Assert-PathBelow -Path $Resolved -Root $BuildRoot `
        -Description 'Trace executable'
    return $Resolved
}

function Assert-FixedBackendPolicy {
    param([Parameter(Mandatory = $true)][string]$Path)
    $HelpText = (& $Path --help 2>&1 | Out-String)
    if ($LASTEXITCODE -ne 0) {
        throw "llama-ranktrace --help failed with exit code $LASTEXITCODE"
    }
    foreach ($RequiredText in @(
        'CPU only',
        'mmap enabled',
        'mlock disabled',
        'batch=1',
        'ubatch=1'
    )) {
        if ($HelpText.IndexOf(
            $RequiredText,
            [System.StringComparison]::OrdinalIgnoreCase
        ) -lt 0) {
            throw (
                'Trace executable does not declare the required fixed backend ' +
                "policy; missing help text: $RequiredText"
            )
        }
    }
}

function Get-CorpusRecord {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Id
    )
    if ($Id -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$') {
        throw "Unsafe sequence_id syntax: $Id"
    }
    $Matches = @()
    foreach ($Line in Get-Content -LiteralPath $Path -Encoding UTF8) {
        if ([string]::IsNullOrWhiteSpace($Line)) {
            continue
        }
        try {
            $Record = $Line | ConvertFrom-Json
        } catch {
            throw "Invalid JSONL record in ${Path}: $($_.Exception.Message)"
        }
        if ([string]::Equals(
            [string]$Record.sequence_id,
            $Id,
            [System.StringComparison]::Ordinal
        )) {
            $Matches += $Record
        }
    }
    if ($Matches.Count -ne 1) {
        throw (
            "Expected one exact corpus record for sequence_id '$Id'; " +
            "found $($Matches.Count)."
        )
    }
    $Selected = $Matches[0]
    foreach ($Field in @(
        'prompt_domain',
        'prompt_text',
        'continuation_text',
        'split'
    )) {
        if (-not ($Selected.PSObject.Properties.Name -contains $Field) -or
            [string]::IsNullOrWhiteSpace([string]$Selected.$Field)) {
            throw "Corpus record '$Id' has an empty or missing $Field."
        }
    }
    return $Selected
}

function Assert-CompletedRawManifest {
    param(
        [Parameter(Mandatory = $true)][string]$Directory,
        [Parameter(Mandatory = $true)][string]$ExpectedMode
    )
    $ManifestPath = Join-Path $Directory 'manifest.json'
    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
        throw "Trace backend did not commit manifest.json in $Directory"
    }
    $Manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 |
        ConvertFrom-Json
    if ([string]$Manifest.mode -ne $ExpectedMode) {
        throw "Raw manifest mode is '$($Manifest.mode)', expected '$ExpectedMode'."
    }
    if ($Manifest.model_sha256_verified_by_tool -ne $true -or
        -not [string]::Equals(
            [string]$Manifest.observed_model_sha256,
            $ExpectedModelSha256,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
        throw 'The trace backend did not authenticate the authoritative model.'
    }
    if ($Manifest.backend.cpu_only -ne $true -or
        [int]$Manifest.backend.n_gpu_layers -ne 0 -or
        $Manifest.model_open_policy.read_only -ne $true -or
        $Manifest.model_open_policy.mmap -ne $true -or
        $Manifest.model_open_policy.mlock -ne $false -or
        [int]$Manifest.execution.n_batch -ne 1 -or
        [int]$Manifest.execution.n_ubatch -ne 1 -or
        $Manifest.execution.warmup -ne $false) {
        throw 'Committed manifest violates the required CPU/read-only-mmap policy.'
    }
    if ([long]$Manifest.queue.dropped_record_count -ne 0) {
        throw 'Dropped-record count is nonzero.'
    }
    if ([string]$Manifest.run_status -ne 'complete') {
        Write-Warning (
            "Capture stopped cleanly with status '$($Manifest.run_status)'. " +
            "Resume offset: $($Manifest.resume_capture_token_offset)"
        )
    }
    return $ManifestPath
}

$ResolvedModel = Resolve-ExistingFile -Path $ModelPath `
    -Description 'Authoritative GGUF'
$ResolvedCorpus = Resolve-ExistingFile -Path $CorpusPath `
    -Description 'Screening corpus'
Assert-PathBelow -Path $ResolvedCorpus -Root $WorkDir `
    -Description 'Corpus'
$ResolvedOutput = Resolve-NewTraceDirectory -Path $OutputDir
$ResolvedExecutable = Resolve-TraceExecutable -Candidate $Executable
$CorpusRecord = Get-CorpusRecord -Path $ResolvedCorpus -Id $SequenceId

Assert-FixedBackendPolicy -Path $ResolvedExecutable

$Arguments = @(
    '--mode', 'enumerate',
    '--model', $ResolvedModel,
    '--output', $ResolvedOutput,
    '--prompt', [string]$CorpusRecord.prompt_text,
    '--teacher-text', [string]$CorpusRecord.continuation_text,
    '--max-committed-tokens', '1',
    '--expected-model-sha256', $ExpectedModelSha256,
    '--sample-id', "enumeration-$SequenceId",
    '--sequence-id', $SequenceId,
    '--prompt-domain', [string]$CorpusRecord.prompt_domain,
    '--threads', [string]$Threads,
    '--ctx-size', [string]$ContextSize,
    '--min-system-available-bytes', [string]$MinimumSystemAvailableBytes,
    '--write-final-logits'
)

Write-Host "Enumerating one committed token for sequence '$SequenceId'."
& $ResolvedExecutable @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "Graph enumeration failed with exit code $LASTEXITCODE"
}
$ManifestPath = Assert-CompletedRawManifest -Directory $ResolvedOutput `
    -ExpectedMode 'enumerate'
Write-Host "Immutable graph enumeration committed: $ManifestPath"
