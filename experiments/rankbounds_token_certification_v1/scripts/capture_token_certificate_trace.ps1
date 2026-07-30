<#
.SYNOPSIS
Captures authenticated, genuine final-block token-certificate traces.

.DESCRIPTION
The immutable llama-ranktrace backend is pinned to llama.cpp commit
0e4a0362239713ea95a6864a17a8de4b0ad90d62.  This wrapper authenticates the
local executable, copied graph enumeration, exact capture map, corpus/splits,
and completed raw payloads.  Model execution is CPU-only, teacher-forced,
read-only mmap, mlock=false, warm-up=false, batch=1, and ubatch=1.

Actions:
  SelfTest             Authenticate local inputs and run backend self-test.
  Capture              Capture one selected sequence into a new trace folder.
  CallbackEquivalence  Run identical disabled/capture evaluations and require
                       byte-identical full F32 logits.
  Corpus128            Capture 8 positions from each of 16 whole sequences;
                       supports immutable part-level resume.

No action free-runs target generation.  Capture and CallbackEquivalence always
write the complete 248,320-entry F32 logit vector for every committed token.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File `
  .\scripts\capture_token_certificate_trace.ps1 `
  -Action Capture -SequenceId prose_train_01 `
  -MaxCommittedTokens 1 -OutputDir traces\smoke_prose_train_01

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File `
  .\scripts\capture_token_certificate_trace.ps1 `
  -Action Corpus128 -OutputDir traces\pilot_128
#>
[CmdletBinding()]
param(
    [ValidateSet('SelfTest', 'Capture', 'CallbackEquivalence', 'Corpus128')]
    [string]$Action = 'Capture',

    [string]$OutputDir = '',

    [string]$SequenceId = 'prose_train_01',

    [ValidateRange(1, 1024)]
    [int]$MaxCommittedTokens = 1,

    [ValidateRange(0, [int]::MaxValue)]
    [int]$CaptureTokenOffset = 0,

    [switch]$Resume,

    [string]$ModelPath =
        'C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf',

    [string]$CorpusPath = '',

    [string]$CaptureMapPath = '',

    [string]$Executable = '',

    [string]$PythonExecutable =
        'C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe',

    [ValidateRange(1, 64)]
    [int]$Threads = 6,

    [ValidateRange(32, 1048576)]
    [int]$ContextSize = 512,

    [ValidateRange(1, [long]::MaxValue)]
    [long]$QueueItems = 32,

    [ValidateRange(2097152, [long]::MaxValue)]
    [long]$QueueBytes = 134217728,

    [ValidateRange(1048576, [long]::MaxValue)]
    [long]$MaxTensorBytes = 2097152,

    [ValidateRange(1, [long]::MaxValue)]
    [long]$MinimumSystemAvailableBytes = 6442450944
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ExpectedModelSha256 =
    'd1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59'
$PinnedLlamaCommit = '0e4a0362239713ea95a6864a17a8de4b0ad90d62'
$ExpectedExecutableSha256 =
    '1f6469095d1295b8d5e230cc673214188cf9800a8f2018bcee8e8eae2dc84093'
$ExpectedGraphSha256 =
    '2f9ca94133c1908ae7dc738be23d2f2a2875dde7ab8edc8c7cdeb5433185c852'
$ExpectedEnumerationManifestSha256 =
    'b5bb8ffb1ce3f95e0953a3a1a3f136ba73404a7851443bd446169efd033beac0'
$ExpectedCorpusSha256 =
    '7fcdda0cb659f73850b367f17ff76aabdf09834f34e9315344e4c130f6165f40'
$ScriptDir = Split-Path -Parent $PSCommandPath
$WorkDir = [System.IO.Path]::GetFullPath((Join-Path $ScriptDir '..'))
$TraceRoot = [System.IO.Path]::GetFullPath((Join-Path $WorkDir 'traces'))
$BuildRoot = [System.IO.Path]::GetFullPath(
    (Join-Path $WorkDir 'build\llama-ranktrace')
)
$AuthenticatedGraphRoot = [System.IO.Path]::GetFullPath(
    (Join-Path $WorkDir 'provenance\authenticated_graph')
)
$ValidationScript = [System.IO.Path]::GetFullPath(
    (Join-Path $ScriptDir 'trace_capture_validation.py')
)
$AllowedRoles = @(
    'x_gu',
    'selected_experts',
    'routing_weights',
    'x_down',
    'gate_reference',
    'up_reference',
    'swiglu_reference',
    'down_reference',
    'aggregate_reference',
    'final_logits',
    'diagnostic',
    'raw'
)

if ([string]::IsNullOrWhiteSpace($CorpusPath)) {
    $CorpusPath = Join-Path $WorkDir 'corpus\teacher_forced_sequences.jsonl'
}
if ([string]::IsNullOrWhiteSpace($CaptureMapPath)) {
    $CaptureMapPath = Join-Path `
        $WorkDir 'config\token_certificate_final_block_capture_map.json'
}
if ([string]::IsNullOrWhiteSpace($Executable)) {
    $Executable = Join-Path `
        $BuildRoot 'bin\llama-ranktrace.exe'
}

function Resolve-ExistingFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Description
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$Description does not exist: $Path"
    }
    $Resolved = [System.IO.Path]::GetFullPath(
        (Resolve-Path -LiteralPath $Path).Path
    )
    $Item = Get-Item -LiteralPath $Resolved -Force
    if (($Item.Attributes -band
        [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "$Description may not be a reparse point: $Resolved"
    }
    return $Resolved
}

function Resolve-WorkRelativePath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $WorkDir $Path))
}

function Assert-PathBelow {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Description
    )
    $Prefix = $Root.TrimEnd('\') + '\'
    if (-not $Path.StartsWith(
        $Prefix,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "$Description must be below $Root, got: $Path"
    }
}

function Assert-NoReparseAncestry {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$StopRoot
    )
    $Current = $Path
    while (-not [string]::IsNullOrWhiteSpace($Current)) {
        if (Test-Path -LiteralPath $Current) {
            $Item = Get-Item -LiteralPath $Current -Force
            if (($Item.Attributes -band
                [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Output ancestry contains a reparse point: $Current"
            }
        }
        if ($Current.Equals(
            $StopRoot,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
            return
        }
        $Next = Split-Path -Parent $Current
        if ([string]::IsNullOrWhiteSpace($Next) -or $Next -eq $Current) {
            break
        }
        $Current = $Next
    }
    throw "Output path ancestry did not reach WORK_DIR: $Path"
}

function Resolve-OutputRoot {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][bool]$AllowExisting
    )
    if ([string]::IsNullOrWhiteSpace($Path)) {
        throw "-OutputDir is required for action $Action."
    }
    $Resolved = Resolve-WorkRelativePath $Path
    Assert-PathBelow $Resolved $TraceRoot 'Output directory'
    Assert-NoReparseAncestry $Resolved $WorkDir
    if ($AllowExisting) {
        if (-not (Test-Path -LiteralPath $Resolved -PathType Container)) {
            throw "Resume output directory does not exist: $Resolved"
        }
    } elseif (Test-Path -LiteralPath $Resolved) {
        throw (
            'Immutable capture policy requires a new output directory; ' +
            "the path already exists: $Resolved"
        )
    }
    return $Resolved
}

function Get-Sha256 {
    param([Parameter(Mandatory = $true)][string]$Path)
    return (
        Get-FileHash -LiteralPath $Path -Algorithm SHA256
    ).Hash.ToLowerInvariant()
}

function Assert-ExactHash {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Expected,
        [Parameter(Mandatory = $true)][string]$Description
    )
    $Observed = Get-Sha256 $Path
    if ($Observed -cne $Expected) {
        throw (
            "$Description SHA-256 mismatch: expected $Expected, " +
            "observed $Observed at $Path"
        )
    }
}

function Read-Corpus {
    param([Parameter(Mandatory = $true)][string]$Path)
    $Records = @()
    foreach ($Line in Get-Content -LiteralPath $Path -Encoding UTF8) {
        if ([string]::IsNullOrWhiteSpace($Line)) {
            continue
        }
        try {
            $Record = $Line | ConvertFrom-Json
        } catch {
            throw "Invalid JSONL record in ${Path}: $($_.Exception.Message)"
        }
        foreach ($Field in @(
            'sequence_id',
            'prompt_domain',
            'split',
            'prompt_text',
            'continuation_text',
            'requested_committed_positions'
        )) {
            if (-not ($Record.PSObject.Properties.Name -contains $Field)) {
                throw "Corpus record is missing $Field."
            }
        }
        if ([string]$Record.sequence_id -notmatch
            '^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$') {
            throw "Unsafe sequence ID: $($Record.sequence_id)"
        }
        if ([string]::IsNullOrWhiteSpace([string]$Record.prompt_text) -or
            [string]::IsNullOrWhiteSpace([string]$Record.continuation_text)) {
            throw "Corpus record '$($Record.sequence_id)' has empty text."
        }
        if ([int]$Record.requested_committed_positions -lt 8) {
            throw (
                "Corpus record '$($Record.sequence_id)' requests fewer than " +
                'eight committed positions.'
            )
        }
        $Records += $Record
    }
    if ($Records.Count -ne 16) {
        throw "Token-certificate corpus must contain 16 sequences, got $($Records.Count)."
    }
    $Duplicates = @(
        $Records | Group-Object sequence_id |
            Where-Object { $_.Count -ne 1 }
    )
    if ($Duplicates.Count -ne 0) {
        throw 'Corpus sequence IDs are not unique.'
    }
    $ExpectedSplitCounts = @{
        train = 8
        validation = 4
        test = 4
    }
    foreach ($Split in $ExpectedSplitCounts.Keys) {
        $Count = @($Records | Where-Object {
            [string]$_.split -ceq $Split
        }).Count
        if ($Count -ne $ExpectedSplitCounts[$Split]) {
            throw (
                "Corpus split '$Split' has $Count sequences; expected " +
                "$($ExpectedSplitCounts[$Split])."
            )
        }
    }
    $DomainCounts = @(
        $Records | Group-Object prompt_domain
    )
    if ($DomainCounts.Count -ne 8 -or
        @($DomainCounts | Where-Object { $_.Count -ne 2 }).Count -ne 0) {
        throw 'Corpus must contain exactly two sequences in each of eight domains.'
    }
    return $Records
}

function Select-CorpusRecord {
    param(
        [Parameter(Mandatory = $true)][object[]]$Records,
        [Parameter(Mandatory = $true)][string]$Id
    )
    $Matches = @($Records | Where-Object {
        [string]::Equals(
            [string]$_.sequence_id,
            $Id,
            [System.StringComparison]::Ordinal
        )
    })
    if ($Matches.Count -ne 1) {
        throw "Expected one exact corpus record '$Id'; found $($Matches.Count)."
    }
    return $Matches[0]
}

function Assert-ModelVerification {
    param([Parameter(Mandatory = $true)][string]$ResolvedModel)
    $ExpectedPath = [System.IO.Path]::GetFullPath(
        'C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf'
    )
    if (-not $ResolvedModel.Equals(
        $ExpectedPath,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "Only the authoritative GGUF path is allowed: $ExpectedPath"
    }
    $VerificationPath = Join-Path `
        $WorkDir 'provenance\model_verification.json'
    $Verification = Get-Content -LiteralPath $VerificationPath `
        -Raw -Encoding UTF8 | ConvertFrom-Json
    if ([string]$Verification.status -cne 'verified' -or
        $Verification.model.sha256_verified -ne $true -or
        [string]$Verification.model.observed_sha256 -cne
            $ExpectedModelSha256 -or
        [long]$Verification.model.file_size_bytes -ne
            (Get-Item -LiteralPath $ResolvedModel).Length -or
        [string]$Verification.gguf.access_mode -cne
            'read_only_file_backed_mmap') {
        throw 'The isolated model verification record is absent, stale, or failed.'
    }
}

function Assert-BackendPolicy {
    param([Parameter(Mandatory = $true)][string]$ResolvedExecutable)
    $HelpText = (& $ResolvedExecutable --help 2>&1 | Out-String)
    if ($LASTEXITCODE -ne 0) {
        throw "llama-ranktrace --help failed with exit code $LASTEXITCODE."
    }
    foreach ($Marker in @(
        'CPU only',
        'n_gpu_layers=0',
        'mmap enabled',
        'mlock disabled',
        'warmup absent/disabled',
        'batch=1',
        'ubatch=1',
        'teacher forcing only'
    )) {
        if ($HelpText.IndexOf(
            $Marker,
            [System.StringComparison]::OrdinalIgnoreCase
        ) -lt 0) {
            throw "Backend fixed-policy marker is missing: $Marker"
        }
    }
}

function Get-AuthenticatedCaptureArguments {
    param(
        [Parameter(Mandatory = $true)][string]$ResolvedMap,
        [Parameter(Mandatory = $true)][string]$ResolvedGraph,
        [Parameter(Mandatory = $true)][string]$ResolvedEnumerationManifest
    )
    $Map = Get-Content -LiteralPath $ResolvedMap -Raw -Encoding UTF8 |
        ConvertFrom-Json
    if ([string]$Map.schema -cne
            'rankbounds-token-certification-capture-map-v1' -or
        [string]$Map.capture_scope -cne 'full_final_block' -or
        [string]$Map.approval_status -cne 'pass' -or
        [string]$Map.model_sha256 -cne $ExpectedModelSha256 -or
        [string]$Map.llama_cpp_commit -cne $PinnedLlamaCommit -or
        [string]$Map.backend_executable_sha256 -cne
            $ExpectedExecutableSha256 -or
        [string]$Map.graph_sha256 -cne $ExpectedGraphSha256 -or
        [string]$Map.enumeration_manifest_sha256 -cne
            $ExpectedEnumerationManifestSha256 -or
        $Map.write_final_logits -ne $true) {
        throw 'Final-block capture map authentication failed.'
    }
    $Enumeration = Get-Content -LiteralPath $ResolvedEnumerationManifest `
        -Raw -Encoding UTF8 | ConvertFrom-Json
    if ([string]$Enumeration.mode -cne 'enumerate' -or
        $Enumeration.model_sha256_verified_by_tool -ne $true -or
        [string]$Enumeration.observed_model_sha256 -cne
            $ExpectedModelSha256 -or
        [string]$Enumeration.llama_cpp_commit -cne $PinnedLlamaCommit -or
        $Enumeration.model_open_policy.read_only -ne $true -or
        $Enumeration.model_open_policy.mmap -ne $true -or
        $Enumeration.model_open_policy.mlock -ne $false) {
        throw 'Copied graph enumeration manifest is not authoritative.'
    }

    $GraphByName = @{}
    foreach ($Line in Get-Content -LiteralPath $ResolvedGraph -Encoding UTF8) {
        if ([string]::IsNullOrWhiteSpace($Line)) {
            continue
        }
        $Record = $Line | ConvertFrom-Json
        $Name = [string]$Record.name
        if (-not $GraphByName.ContainsKey($Name)) {
            $GraphByName[$Name] = @()
        }
        $GraphByName[$Name] += $Record
    }

    $Captures = @($Map.captures)
    if ($Captures.Count -ne 28) {
        throw "Final-block map must contain 28 captures, got $($Captures.Count)."
    }
    $DuplicateNames = @(
        $Captures | Group-Object name | Where-Object { $_.Count -ne 1 }
    )
    $DuplicateOrdinals = @(
        $Captures | Group-Object ordinal | Where-Object { $_.Count -ne 1 }
    )
    if ($DuplicateNames.Count -ne 0 -or $DuplicateOrdinals.Count -ne 0) {
        throw 'Capture map has duplicate exact names or ordinals.'
    }
    foreach ($Capture in $Captures) {
        $Name = [string]$Capture.name
        $Role = [string]$Capture.role
        if ([string]::IsNullOrWhiteSpace($Name) -or
            $Name.IndexOfAny([char[]]"*?`r`n`0=") -ge 0) {
            throw "Capture name is not an exact safe name: '$Name'"
        }
        if ($AllowedRoles -notcontains $Role) {
            throw "Unsupported semantic role '$Role' for '$Name'."
        }
        if (-not $GraphByName.ContainsKey($Name) -or
            @($GraphByName[$Name]).Count -ne 1) {
            throw (
                "Capture name '$Name' does not identify exactly one node in " +
                'the authenticated graph.'
            )
        }
        $GraphRecord = @($GraphByName[$Name])[0]
        if ([string]$GraphRecord.operation -cne
                [string]$Capture.operation -or
            [string]$GraphRecord.dtype -cne [string]$Capture.dtype -or
            (@($GraphRecord.shape) -join ',') -cne
                (@($Capture.shape) -join ',')) {
            throw "Authenticated graph metadata differs for '$Name'."
        }
    }
    foreach ($RequiredName in @(
        'attn_residual-39',
        'attn_post_norm-39',
        'ffn_moe_logits-39',
        'ffn_moe_topk-39',
        'ffn_moe_weights_norm-39',
        'ffn_moe_gate-39',
        'ffn_moe_up-39',
        'ffn_moe_swiglu-39',
        'ffn_moe_down-39',
        'ffn_moe_out-39',
        'ffn_shexp_gated-39',
        'l_out-39',
        'norm',
        'h_nextn',
        'result_norm',
        'result_output'
    )) {
        if (@($Captures | Where-Object {
            [string]$_.name -ceq $RequiredName
        }).Count -ne 1) {
            throw "Required Level-0 tensor is missing: $RequiredName"
        }
    }
    $Arguments = @()
    foreach ($Capture in @($Captures | Sort-Object ordinal)) {
        $Arguments += @(
            '--capture',
            "$($Capture.name)=$($Capture.role)"
        )
    }
    return $Arguments
}

function Assert-RawManifest {
    param(
        [Parameter(Mandatory = $true)][string]$Directory,
        [Parameter(Mandatory = $true)][string]$ExpectedMode,
        [Parameter(Mandatory = $true)][string]$ExpectedSequence,
        [Parameter(Mandatory = $true)][int]$ExpectedOffset
    )
    $ManifestPath = Join-Path $Directory 'manifest.json'
    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
        throw "Trace backend did not commit manifest.json in $Directory"
    }
    $Manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 |
        ConvertFrom-Json
    if ([string]$Manifest.format -cne 'llama-ranktrace-raw-v1' -or
        [string]$Manifest.mode -cne $ExpectedMode -or
        [string]$Manifest.run_status -notin @(
            'complete',
            'stopped_low_system_memory'
        ) -or
        [string]$Manifest.sequence_id -cne $ExpectedSequence -or
        [int]$Manifest.capture_token_offset -ne $ExpectedOffset -or
        $Manifest.model_sha256_verified_by_tool -ne $true -or
        [string]$Manifest.observed_model_sha256 -cne
            $ExpectedModelSha256 -or
        [string]$Manifest.llama_cpp_commit -cne $PinnedLlamaCommit -or
        $Manifest.backend.cpu_only -ne $true -or
        [int]$Manifest.backend.n_gpu_layers -ne 0 -or
        $Manifest.model_open_policy.read_only -ne $true -or
        $Manifest.model_open_policy.mmap -ne $true -or
        $Manifest.model_open_policy.mlock -ne $false -or
        [int]$Manifest.execution.n_batch -ne 1 -or
        [int]$Manifest.execution.n_ubatch -ne 1 -or
        $Manifest.execution.warmup -ne $false -or
        [long]$Manifest.queue.dropped_record_count -ne 0 -or
        $Manifest.final_logits_written -ne $true) {
        throw "Raw trace manifest contract failed: $ManifestPath"
    }
    return $Manifest
}

function Invoke-TraceBackend {
    param(
        [Parameter(Mandatory = $true)][ValidateSet('capture', 'disabled')]
        [string]$Mode,
        [Parameter(Mandatory = $true)][object]$Record,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][int]$Offset,
        [Parameter(Mandatory = $true)][int]$TokenCount,
        [Parameter(Mandatory = $true)][string]$SampleId,
        [Parameter(Mandatory = $true)][string]$ResolvedModel,
        [Parameter(Mandatory = $true)][string]$ResolvedExecutable,
        [Parameter(Mandatory = $true)][string[]]$CaptureArguments
    )
    if (Test-Path -LiteralPath $Destination) {
        throw "Backend destination already exists: $Destination"
    }
    $Arguments = @(
        '--mode', $Mode,
        '--model', $ResolvedModel,
        '--output', $Destination,
        '--prompt', [string]$Record.prompt_text,
        '--teacher-text', [string]$Record.continuation_text,
        '--capture-token-offset', [string]$Offset,
        '--max-committed-tokens', [string]$TokenCount,
        '--expected-model-sha256', $ExpectedModelSha256,
        '--sample-id', $SampleId,
        '--sequence-id', [string]$Record.sequence_id,
        '--prompt-domain', [string]$Record.prompt_domain,
        '--threads', [string]$Threads,
        '--ctx-size', [string]$ContextSize,
        '--queue-items', [string]$QueueItems,
        '--queue-bytes', [string]$QueueBytes,
        '--max-tensor-bytes', [string]$MaxTensorBytes,
        '--min-system-available-bytes',
            [string]$MinimumSystemAvailableBytes,
        '--write-final-logits'
    )
    if ($Mode -ceq 'capture') {
        $Arguments += $CaptureArguments
    }
    # Route backend stdout to the host stream so it cannot become part of this
    # function's success-output return value alongside the parsed manifest.
    & $ResolvedExecutable @Arguments |
        ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) {
        throw (
            "llama-ranktrace $Mode failed with exit code $LASTEXITCODE; " +
            "completed immutable outputs remain at $Destination"
        )
    }
    return Assert-RawManifest `
        -Directory $Destination `
        -ExpectedMode $Mode `
        -ExpectedSequence ([string]$Record.sequence_id) `
        -ExpectedOffset $Offset
}

function Invoke-Level0Validation {
    param(
        [Parameter(Mandatory = $true)][string]$Directory,
        [Parameter(Mandatory = $true)][string]$ResolvedMap
    )
    & $PythonExecutable $ValidationScript `
        validate `
        --trace-dir $Directory `
        --capture-map $ResolvedMap |
        ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) {
        throw "Level-0 trace validation failed for $Directory"
    }
}

function Write-JsonAtomic {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][object]$Value
    )
    $Partial = "$Path.partial"
    $Json = $Value | ConvertTo-Json -Depth 16
    [System.IO.File]::WriteAllText(
        $Partial,
        $Json + [Environment]::NewLine,
        [System.Text.UTF8Encoding]::new($false)
    )
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        Move-Item -LiteralPath $Partial -Destination $Path -Force
    } else {
        [System.IO.File]::Move($Partial, $Path)
    }
}

function Read-ExistingPart {
    param(
        [Parameter(Mandatory = $true)][string]$PartDirectory,
        [Parameter(Mandatory = $true)][object]$Record,
        [Parameter(Mandatory = $true)][int]$Offset,
        [Parameter(Mandatory = $true)][string]$ResolvedMap
    )
    $Manifest = Assert-RawManifest `
        -Directory $PartDirectory `
        -ExpectedMode 'capture' `
        -ExpectedSequence ([string]$Record.sequence_id) `
        -ExpectedOffset $Offset
    if (-not (Test-Path -LiteralPath (
        Join-Path $PartDirectory 'level0_validation.json'
    ) -PathType Leaf)) {
        Invoke-Level0Validation $PartDirectory $ResolvedMap
    }
    return $Manifest
}

if ($QueueBytes -lt ($MaxTensorBytes + 4096)) {
    throw 'QueueBytes must exceed MaxTensorBytes by at least 4096 bytes.'
}
$ResolvedExecutable = Resolve-ExistingFile $Executable `
    'isolated llama-ranktrace executable'
$ResolvedMap = Resolve-ExistingFile $CaptureMapPath 'capture map'
$ResolvedCorpus = Resolve-ExistingFile $CorpusPath 'teacher-forced corpus'
$ResolvedGraph = Resolve-ExistingFile (
    Join-Path $AuthenticatedGraphRoot 'graph.jsonl'
) 'authenticated graph'
$ResolvedEnumerationManifest = Resolve-ExistingFile (
    Join-Path $AuthenticatedGraphRoot 'manifest.json'
) 'authenticated enumeration manifest'
$ResolvedValidationScript = Resolve-ExistingFile $ValidationScript `
    'trace validation helper'
Assert-PathBelow $ResolvedExecutable $BuildRoot 'trace executable'
Assert-PathBelow $ResolvedMap $WorkDir 'capture map'
Assert-PathBelow $ResolvedCorpus $WorkDir 'corpus'
Assert-PathBelow $ResolvedGraph $WorkDir 'authenticated graph'
Assert-PathBelow $ResolvedEnumerationManifest $WorkDir `
    'authenticated enumeration manifest'
Assert-PathBelow $ResolvedValidationScript $WorkDir 'validation helper'
Assert-ExactHash $ResolvedExecutable $ExpectedExecutableSha256 `
    'llama-ranktrace executable'
Assert-ExactHash $ResolvedGraph $ExpectedGraphSha256 'authenticated graph'
Assert-ExactHash $ResolvedEnumerationManifest `
    $ExpectedEnumerationManifestSha256 'enumeration manifest'
Assert-ExactHash $ResolvedCorpus $ExpectedCorpusSha256 'teacher-forced corpus'
Assert-BackendPolicy $ResolvedExecutable
$CaptureArguments = @(
    Get-AuthenticatedCaptureArguments `
        $ResolvedMap $ResolvedGraph $ResolvedEnumerationManifest
)
$Records = @(Read-Corpus $ResolvedCorpus)

if ($Action -ceq 'SelfTest') {
    & $ResolvedExecutable --self-test
    if ($LASTEXITCODE -ne 0) {
        throw "llama-ranktrace self-test failed with exit code $LASTEXITCODE."
    }
    Write-Host (
        "PASS: authenticated backend self-test, $($CaptureArguments.Count / 2) " +
        'exact graph captures, and 16-sequence corpus.'
    )
    return
}

$ResolvedModel = Resolve-ExistingFile $ModelPath 'authoritative GGUF'
Assert-ModelVerification $ResolvedModel

if ($Action -ceq 'Capture') {
    if ($Resume) {
        throw '-Resume is only valid with -Action Corpus128.'
    }
    $ResolvedOutput = Resolve-OutputRoot $OutputDir $false
    $Record = Select-CorpusRecord $Records $SequenceId
    $Manifest = Invoke-TraceBackend `
        -Mode 'capture' `
        -Record $Record `
        -Destination $ResolvedOutput `
        -Offset $CaptureTokenOffset `
        -TokenCount $MaxCommittedTokens `
        -SampleId "level0-$SequenceId-offset$CaptureTokenOffset" `
        -ResolvedModel $ResolvedModel `
        -ResolvedExecutable $ResolvedExecutable `
        -CaptureArguments $CaptureArguments
    if ([string]$Manifest.run_status -cne 'complete') {
        throw (
            "Capture stopped before completion; resume offset is " +
            "$($Manifest.resume_capture_token_offset). Preserve this shard."
        )
    }
    Invoke-Level0Validation $ResolvedOutput $ResolvedMap
    Write-Host "Validated immutable Level-0 capture: $ResolvedOutput"
    return
}

if ($Action -ceq 'CallbackEquivalence') {
    if ($Resume) {
        throw '-Resume is only valid with -Action Corpus128.'
    }
    $ResolvedOutput = Resolve-OutputRoot $OutputDir $false
    New-Item -ItemType Directory -Path $ResolvedOutput | Out-Null
    $Record = Select-CorpusRecord $Records $SequenceId
    $Disabled = Join-Path $ResolvedOutput 'callback_disabled'
    $Enabled = Join-Path $ResolvedOutput 'callback_enabled'
    $DisabledManifest = Invoke-TraceBackend `
        -Mode 'disabled' `
        -Record $Record `
        -Destination $Disabled `
        -Offset $CaptureTokenOffset `
        -TokenCount $MaxCommittedTokens `
        -SampleId "callback-disabled-$SequenceId-offset$CaptureTokenOffset" `
        -ResolvedModel $ResolvedModel `
        -ResolvedExecutable $ResolvedExecutable `
        -CaptureArguments $CaptureArguments
    $EnabledManifest = Invoke-TraceBackend `
        -Mode 'capture' `
        -Record $Record `
        -Destination $Enabled `
        -Offset $CaptureTokenOffset `
        -TokenCount $MaxCommittedTokens `
        -SampleId "callback-enabled-$SequenceId-offset$CaptureTokenOffset" `
        -ResolvedModel $ResolvedModel `
        -ResolvedExecutable $ResolvedExecutable `
        -CaptureArguments $CaptureArguments
    if ([string]$DisabledManifest.run_status -cne 'complete' -or
        [string]$EnabledManifest.run_status -cne 'complete') {
        throw 'Callback equivalence inputs did not both complete.'
    }
    Invoke-Level0Validation $Enabled $ResolvedMap
    & $PythonExecutable $ValidationScript `
        compare `
        --disabled-dir $Disabled `
        --enabled-dir $Enabled `
        --output-json (Join-Path $ResolvedOutput 'callback_equivalence.json') `
        --output-csv (Join-Path $ResolvedOutput 'backend_equivalence.csv') |
        ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) {
        throw (
            'Callback-enabled versus callback-disabled equivalence failed. ' +
            "Treat this as a blocking backend soundness failure: $ResolvedOutput"
        )
    }
    Write-Host "PASS: byte-exact callback equivalence at $ResolvedOutput"
    return
}

if ($Action -cne 'Corpus128') {
    throw "Unhandled action: $Action"
}
if ($CaptureTokenOffset -ne 0 -or $MaxCommittedTokens -ne 1) {
    Write-Warning (
        'Corpus128 ignores -CaptureTokenOffset and -MaxCommittedTokens; it ' +
        'commits exactly eight positions per whole sequence.'
    )
}
$ResolvedOutput = Resolve-OutputRoot $OutputDir $Resume.IsPresent
if (-not $Resume) {
    New-Item -ItemType Directory -Path $ResolvedOutput | Out-Null
}
$SetManifestPath = Join-Path $ResolvedOutput 'capture_set.json'
$PartResults = @()
$TotalCommitted = 0

foreach ($Record in $Records) {
    $Offset = 0
    while ($Offset -lt 8) {
        $PartName = '{0}__offset_{1:d3}' -f (
            [string]$Record.sequence_id
        ), $Offset
        $PartDirectory = Join-Path $ResolvedOutput $PartName
        if (Test-Path -LiteralPath $PartDirectory) {
            if (-not $Resume) {
                throw "Unexpected existing immutable part: $PartDirectory"
            }
            $PartManifest = Read-ExistingPart `
                $PartDirectory $Record $Offset $ResolvedMap
        } else {
            $Remaining = 8 - $Offset
            Write-Host (
                "Capturing $Remaining position(s) for " +
                "'$($Record.sequence_id)' from offset $Offset."
            )
            $PartManifest = Invoke-TraceBackend `
                -Mode 'capture' `
                -Record $Record `
                -Destination $PartDirectory `
                -Offset $Offset `
                -TokenCount $Remaining `
                -SampleId "pilot128-$($Record.sequence_id)-offset$Offset" `
                -ResolvedModel $ResolvedModel `
                -ResolvedExecutable $ResolvedExecutable `
                -CaptureArguments $CaptureArguments
            if ([int]$PartManifest.committed_token_count -gt 0) {
                Invoke-Level0Validation $PartDirectory $ResolvedMap
            }
        }
        $Observed = [int]$PartManifest.committed_token_count
        $NextOffset = [int]$PartManifest.resume_capture_token_offset
        if ($Observed -le 0 -or $NextOffset -le $Offset -or
            $NextOffset -ne ($Offset + $Observed)) {
            throw (
                "No safe resume progress for '$($Record.sequence_id)' at " +
                "offset $Offset. Preserve $PartDirectory and inspect its manifest."
            )
        }
        $PartResults += [ordered]@{
            sequence_id = [string]$Record.sequence_id
            split = [string]$Record.split
            prompt_domain = [string]$Record.prompt_domain
            capture_token_offset = $Offset
            committed_token_count = $Observed
            resume_capture_token_offset = $NextOffset
            run_status = [string]$PartManifest.run_status
            part_directory = $PartDirectory
            manifest_sha256 = Get-Sha256 (
                Join-Path $PartDirectory 'manifest.json'
            )
            level0_validation_sha256 = Get-Sha256 (
                Join-Path $PartDirectory 'level0_validation.json'
            )
        }
        $Offset = $NextOffset
        $TotalCommitted += $Observed
        $SetManifest = [ordered]@{
            schema = 'rankbounds-token-certification-capture-set-v1'
            run_status = if ($TotalCommitted -eq 128) {
                'complete'
            } else {
                'checkpointed'
            }
            evidence_grade = 'empirical_capture_backend_certificate'
            certification_claim = 'none_level0_trace_capture_only'
            model_sha256 = $ExpectedModelSha256
            llama_cpp_commit = $PinnedLlamaCommit
            corpus_sha256 = $ExpectedCorpusSha256
            split_manifest_sha256 = Get-Sha256 (
                Join-Path $WorkDir 'corpus\split_manifest.json'
            )
            sequence_count_target = 16
            committed_positions_per_sequence_target = 8
            committed_positions_target = 128
            committed_positions_observed = $TotalCommitted
            whole_sequence_split_isolation = $true
            immutable_parts = $PartResults
        }
        Write-JsonAtomic $SetManifestPath $SetManifest
        if ($Offset -lt 8 -and
            [string]$PartManifest.run_status -cne
                'stopped_low_system_memory') {
            throw (
                "Teacher text for '$($Record.sequence_id)' produced fewer than " +
                "eight tokens. Preserve checkpoint: $SetManifestPath"
            )
        }
    }
}
if ($TotalCommitted -ne 128) {
    throw "Corpus capture committed $TotalCommitted positions; expected 128."
}
Write-Host "Validated 128-position capture set: $SetManifestPath"
