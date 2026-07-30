<#
.SYNOPSIS
Captures a staged compact genuine-activation screening set by whole sequence.

.DESCRIPTION
Each selected sequence is run independently with teacher forcing and receives
its own immutable raw output directory. The requested token budget is divided
as evenly as possible across whole sequences. Supported stages are 16, 64, and
256 committed tokens. Stages above 16 require -ExpansionApproved to make the
scientific stop-condition decision explicit.

CaptureMap must be an approved rankbounds-capture-map-v1 JSON object for
capture_mode "compact". It must authenticate the model SHA, pinned llama.cpp
commit, and the unique enumeration manifest/graph hashes under WORK_DIR\traces.
Its captures array contains exact {"name": "...", "role": "..."} objects.
The wrapper requires all four compact roles for every layer 0..39 and constructs
repeatable --capture NAME=ROLE arguments; it exposes no model-hash bypass.

.EXAMPLE
.\scripts\capture_screening.ps1 `
  -OutputDir .\traces\raw\stage_d_16tok `
  -CaptureMap .\traces\capture_map_compact.approved.json `
  -TotalCommittedTokens 16

.EXAMPLE
.\scripts\capture_screening.ps1 `
  -OutputDir .\traces\raw\stage_e_64tok `
  -CaptureMap .\traces\capture_map_compact.approved.json `
  -TotalCommittedTokens 64 -ExpansionApproved
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [Parameter(Mandatory = $true)]
    [string]$CaptureMap,

    [ValidateSet(16, 64, 256)]
    [int]$TotalCommittedTokens = 16,

    [string[]]$SequenceIds = @(
        'prose_train_01',
        'code_train_01',
        'math_train_01',
        'dialogue_train_01',
        'instruction_val_01',
        'structured_val_01',
        'technical_test_01',
        'factual_test_01'
    ),

    [switch]$ExpansionApproved,

    [switch]$ResumeExisting,

    [ValidateRange(0, [int]::MaxValue)]
    [int]$CaptureTokenOffset = 0,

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
    [long]$QueueItems = 64,

    [ValidateRange(8192, [long]::MaxValue)]
    [long]$QueueBytes = 268435456,

    [ValidateRange(1, [long]::MaxValue)]
    [long]$MaxTensorBytes = 67108864,

    [ValidateRange(1, [long]::MaxValue)]
    [long]$MinimumSystemAvailableBytes = 6442450944
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ExpectedModelSha256 =
    'd1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59'
$PinnedLlamaCommit = '0e4a0362239713ea95a6864a17a8de4b0ad90d62'
$ScriptDir = Split-Path -Parent $PSCommandPath
$WorkDir = [System.IO.Path]::GetFullPath((Join-Path $ScriptDir '..'))
$TraceRoot = [System.IO.Path]::GetFullPath((Join-Path $WorkDir 'traces'))
$BuildRoot = [System.IO.Path]::GetFullPath(
    (Join-Path $WorkDir 'build\llama-ranktrace')
)
$RequiredRoles = @(
    'x_gu',
    'selected_experts',
    'routing_weights',
    'x_down'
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

function Resolve-NewTraceDirectory {
    param([string]$Path)
    $FullPath = [System.IO.Path]::GetFullPath($Path)
    Assert-PathBelow $FullPath $TraceRoot 'Output directory'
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
        if ($Next -eq $Ancestor) { break }
        $Ancestor = $Next
    }
    return $FullPath
}

function Resolve-TraceSetDirectory {
    param([string]$Path, [bool]$Resume)
    $FullPath = [System.IO.Path]::GetFullPath($Path)
    Assert-PathBelow $FullPath $TraceRoot 'Output directory'
    if ($Resume) {
        if (-not (Test-Path -LiteralPath $FullPath -PathType Container)) {
            throw "Resume output directory does not exist: $FullPath"
        }
    } elseif (Test-Path -LiteralPath $FullPath) {
        throw (
            'Immutable capture policy requires a new output directory; ' +
            "the path already exists: $FullPath"
        )
    }
    $Ancestor = $FullPath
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
        if ($Next -eq $Ancestor) { break }
        $Ancestor = $Next
    }
    return $FullPath
}

function Resolve-TraceExecutable {
    param([string]$Candidate)
    if (-not [string]::IsNullOrWhiteSpace($Candidate)) {
        $Resolved = Resolve-ExistingFile $Candidate `
            'llama-ranktrace executable'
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
    Assert-PathBelow $Resolved $BuildRoot 'Trace executable'
    return $Resolved
}

function Assert-FixedBackendPolicy {
    param([string]$Path)
    $HelpText = (& $Path --help 2>&1 | Out-String)
    if ($LASTEXITCODE -ne 0) {
        throw "llama-ranktrace --help failed with exit code $LASTEXITCODE"
    }
    foreach ($RequiredText in @(
        'CPU only', 'mmap enabled', 'mlock disabled', 'batch=1', 'ubatch=1'
    )) {
        if ($HelpText.IndexOf(
            $RequiredText,
            [System.StringComparison]::OrdinalIgnoreCase
        ) -lt 0) {
            throw "Trace executable lacks fixed-policy marker: $RequiredText"
        }
    }
}

function Read-Corpus {
    param([string]$Path)
    $Records = @()
    foreach ($Line in Get-Content -LiteralPath $Path -Encoding UTF8) {
        if ([string]::IsNullOrWhiteSpace($Line)) { continue }
        try { $Record = $Line | ConvertFrom-Json } catch {
            throw "Invalid JSONL record in ${Path}: $($_.Exception.Message)"
        }
        foreach ($Field in @(
            'sequence_id',
            'prompt_domain',
            'prompt_text',
            'continuation_text',
            'split'
        )) {
            if (-not ($Record.PSObject.Properties.Name -contains $Field) -or
                [string]::IsNullOrWhiteSpace([string]$Record.$Field)) {
                throw "Corpus record has an empty or missing $Field."
            }
        }
        if ([string]$Record.sequence_id -notmatch
            '^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$') {
            throw "Unsafe corpus sequence_id: $($Record.sequence_id)"
        }
        $Records += $Record
    }
    $DuplicateIds = @(
        $Records | Group-Object sequence_id |
            Where-Object { $_.Count -ne 1 }
    )
    if ($DuplicateIds.Count -ne 0) {
        throw (
            'Corpus has duplicate sequence IDs: ' +
            (($DuplicateIds | ForEach-Object { $_.Name }) -join ', ')
        )
    }
    return $Records
}

function Select-CorpusRecord {
    param([object[]]$Records, [string]$Id)
    if ($Id -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$') {
        throw "Unsafe sequence_id syntax: $Id"
    }
    $Matches = @($Records | Where-Object {
        [string]::Equals(
            [string]$_.sequence_id,
            $Id,
            [System.StringComparison]::Ordinal
        )
    })
    if ($Matches.Count -ne 1) {
        throw "Expected one exact corpus record for '$Id'; found $($Matches.Count)."
    }
    return $Matches[0]
}

function Get-ApprovedCaptureArguments {
    param([string]$Path)
    $ResolvedMap = Resolve-ExistingFile $Path 'Approved capture map'
    Assert-PathBelow $ResolvedMap $WorkDir 'Capture map'
    try {
        $Map = Get-Content -LiteralPath $ResolvedMap -Raw -Encoding UTF8 |
            ConvertFrom-Json
    } catch {
        throw "Capture map is not valid JSON: $($_.Exception.Message)"
    }
    foreach ($Field in @(
        'schema',
        'capture_mode',
        'model_sha256',
        'llama_cpp_commit',
        'enumeration_manifest_sha256',
        'graph_sha256',
        'captures'
    )) {
        if (-not ($Map.PSObject.Properties.Name -contains $Field)) {
            throw "Capture map is missing required top-level field $Field."
        }
    }
    if ([string]$Map.schema -ne 'rankbounds-capture-map-v1' -or
        [string]$Map.capture_mode -ne 'compact') {
        throw 'Screening requires an approved compact rankbounds-capture-map-v1.'
    }
    $ApprovalPass = (
        (($Map.PSObject.Properties.Name -contains 'approval_status') -and
            [string]$Map.approval_status -eq 'pass') -or
        (($Map.PSObject.Properties.Name -contains 'approved') -and
            $Map.approved -eq $true)
    )
    if (-not $ApprovalPass) {
        throw 'Capture map has not passed explicit review.'
    }
    if (-not [string]::Equals(
        [string]$Map.model_sha256,
        $ExpectedModelSha256,
        [System.StringComparison]::OrdinalIgnoreCase
    ) -or -not [string]::Equals(
        [string]$Map.llama_cpp_commit,
        $PinnedLlamaCommit,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw 'Capture map model SHA or llama.cpp commit is not authoritative.'
    }
    foreach ($HashField in @(
        'enumeration_manifest_sha256', 'graph_sha256'
    )) {
        if ([string]$Map.$HashField -notmatch '^[0-9A-Fa-f]{64}$') {
            throw "Capture map $HashField is not a SHA-256 digest."
        }
    }
    $ManifestMatches = @(
        Get-ChildItem -LiteralPath $TraceRoot -Recurse -File |
            Where-Object { $_.Name -eq 'manifest.json' } |
            Where-Object {
                (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash `
                    -eq [string]$Map.enumeration_manifest_sha256
            }
    )
    $GraphMatches = @(
        Get-ChildItem -LiteralPath $TraceRoot -Recurse -File |
            Where-Object { $_.Name -eq 'graph.jsonl' } |
            Where-Object {
                (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash `
                    -eq [string]$Map.graph_sha256
            }
    )
    if ($ManifestMatches.Count -ne 1 -or $GraphMatches.Count -ne 1 -or
        -not [string]::Equals(
            $ManifestMatches[0].DirectoryName,
            $GraphMatches[0].DirectoryName,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
        throw 'Capture-map hashes do not identify one coherent enumeration run.'
    }
    $Enumeration = Get-Content -LiteralPath $ManifestMatches[0].FullName `
        -Raw -Encoding UTF8 | ConvertFrom-Json
    if ([string]$Enumeration.mode -ne 'enumerate' -or
        $Enumeration.model_sha256_verified_by_tool -ne $true -or
        -not [string]::Equals(
            [string]$Enumeration.observed_model_sha256,
            $ExpectedModelSha256,
            [System.StringComparison]::OrdinalIgnoreCase
        ) -or -not [string]::Equals(
            [string]$Enumeration.llama_cpp_commit,
            $PinnedLlamaCommit,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
        throw 'Capture-map hashes resolve to an unauthenticated enumeration.'
    }

    $Selected = @()
    foreach ($Entry in @($Map.captures)) {
        if (-not ($Entry.PSObject.Properties.Name -contains 'name') -or
            -not ($Entry.PSObject.Properties.Name -contains 'role')) {
            throw 'Each capture-map entry requires only exact name and role fields.'
        }
        $Name = [string]$Entry.name
        $Role = [string]$Entry.role
        if ([string]::IsNullOrWhiteSpace($Name) -or
            $Name.IndexOfAny([char[]]"*?`r`n`0=") -ge 0) {
            throw "Capture tensor name is empty or not exact/safe: '$Name'"
        }
        if ($AllowedRoles -notcontains $Role) {
            throw "Unsupported capture-map semantic role: $Role"
        }
        if ($Name -notmatch '-([0-9]+)$') {
            throw "Exact capture name needs the enumerated '-L' suffix: $Name"
        }
        $Layer = [int]$Matches[1]
        if ($Layer -lt 0 -or $Layer -ge 40) {
            throw "Capture-map layer must be in 0..39, got $Layer."
        }
        $ExpectedName = switch ($Role) {
            'x_gu' { "attn_post_norm-$Layer" }
            'selected_experts' { "ffn_moe_topk-$Layer" }
            'routing_weights' { "ffn_moe_weights_norm-$Layer" }
            'x_down' { "ffn_moe_swiglu-$Layer" }
            default { $null }
        }
        if ($RequiredRoles -contains $Role -and $Name -cne $ExpectedName) {
            throw (
                "Approved mapping for $Role layer $Layer is '$Name'; " +
                "authenticated enumeration requires '$ExpectedName'."
            )
        }
        if ($RequiredRoles -contains $Role) {
            $Selected += [pscustomobject]@{
                tensor_name = $Name
                semantic_role = $Role
                layer = $Layer
            }
        }
    }
    foreach ($Role in $RequiredRoles) {
        $RoleEntries = @($Selected | Where-Object {
            $_.semantic_role -eq $Role
        })
        $Layers = @($RoleEntries | ForEach-Object { [int]$_.layer } |
            Sort-Object -Unique)
        if ($RoleEntries.Count -ne 40 -or $Layers.Count -ne 40 -or
            $Layers[0] -ne 0 -or $Layers[-1] -ne 39) {
            throw "Compact map needs exactly one $Role for every layer 0..39."
        }
    }
    $DuplicateNames = @(
        $Selected | Group-Object tensor_name |
            Where-Object { $_.Count -ne 1 }
    )
    if ($DuplicateNames.Count -ne 0) {
        throw (
            'Duplicate exact capture tensor names: ' +
            (($DuplicateNames | ForEach-Object { $_.Name }) -join ', ')
        )
    }
    $Arguments = @()
    foreach ($Entry in @(
        $Selected | Sort-Object layer, semantic_role, tensor_name
    )) {
        $Arguments += @(
            '--capture',
            "$($Entry.tensor_name)=$($Entry.semantic_role)"
        )
    }
    return $Arguments
}

function Read-RawManifest {
    param([string]$Directory)
    $ManifestPath = Join-Path $Directory 'manifest.json'
    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
        throw "Trace backend did not commit manifest.json in $Directory"
    }
    $Manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 |
        ConvertFrom-Json
    if ([string]$Manifest.mode -ne 'capture' -or
        $Manifest.model_sha256_verified_by_tool -ne $true -or
        -not [string]::Equals(
            [string]$Manifest.observed_model_sha256,
            $ExpectedModelSha256,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
        throw 'Raw capture manifest does not authenticate the requested run.'
    }
    if ($Manifest.backend.cpu_only -ne $true -or
        [int]$Manifest.backend.n_gpu_layers -ne 0 -or
        $Manifest.model_open_policy.read_only -ne $true -or
        $Manifest.model_open_policy.mmap -ne $true -or
        $Manifest.model_open_policy.mlock -ne $false -or
        [int]$Manifest.execution.n_batch -ne 1 -or
        [int]$Manifest.execution.n_ubatch -ne 1 -or
        $Manifest.execution.warmup -ne $false) {
        throw 'Committed manifest violates the CPU/read-only-mmap policy.'
    }
    if ([long]$Manifest.queue.dropped_record_count -ne 0) {
        throw 'Dropped-record count is nonzero.'
    }
    return $Manifest
}

function Write-JsonAtomic {
    param([string]$Path, [object]$Value)
    $Partial = "$Path.partial"
    $Json = $Value | ConvertTo-Json -Depth 12
    [System.IO.File]::WriteAllText(
        $Partial,
        $Json + [Environment]::NewLine,
        [System.Text.UTF8Encoding]::new($false)
    )
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        $Backup = "$Path.backup.$([Guid]::NewGuid().ToString('N'))"
        [System.IO.File]::Replace($Partial, $Path, $Backup)
        if (Test-Path -LiteralPath $Backup -PathType Leaf) {
            Remove-Item -LiteralPath $Backup -Force
        }
    } else {
        [System.IO.File]::Move($Partial, $Path)
    }
}

if ($TotalCommittedTokens -gt 16 -and -not $ExpansionApproved) {
    throw (
        '64/256-token capture requires -ExpansionApproved after the preceding ' +
        'stage has zero soundness failures and acceptable paging/economics.'
    )
}
if ($SequenceIds.Count -lt 2) {
    throw 'Screening must include at least two independent sequences.'
}
if ($SequenceIds.Count -gt $TotalCommittedTokens) {
    throw 'TotalCommittedTokens must be at least the number of sequences.'
}
$DuplicateRequestedIds = @(
    $SequenceIds | Group-Object | Where-Object { $_.Count -ne 1 }
)
if ($DuplicateRequestedIds.Count -ne 0) {
    throw 'SequenceIds must be unique.'
}
if ($QueueBytes -lt ($MaxTensorBytes + 4096)) {
    throw 'QueueBytes must exceed MaxTensorBytes by at least 4096.'
}

$ResolvedModel = Resolve-ExistingFile $ModelPath 'Authoritative GGUF'
$ResolvedCorpus = Resolve-ExistingFile $CorpusPath 'Screening corpus'
Assert-PathBelow $ResolvedCorpus $WorkDir 'Corpus'
$ResolvedOutput = Resolve-TraceSetDirectory $OutputDir $ResumeExisting.IsPresent
$ResolvedExecutable = Resolve-TraceExecutable $Executable
$Records = @(Read-Corpus $ResolvedCorpus)
$CaptureArguments = Get-ApprovedCaptureArguments $CaptureMap
Assert-FixedBackendPolicy $ResolvedExecutable

$BaseTokens = [Math]::Floor($TotalCommittedTokens / $SequenceIds.Count)
$Remainder = $TotalCommittedTokens % $SequenceIds.Count
$SequenceResults = @()
$ObservedTotal = 0

for ($Index = 0; $Index -lt $SequenceIds.Count; $Index++) {
    $SequenceId = [string]$SequenceIds[$Index]
    $Record = Select-CorpusRecord $Records $SequenceId
    $Requested = [int]$BaseTokens
    if ($Index -lt $Remainder) {
        $Requested++
    }
    $SequenceOutput = Join-Path $ResolvedOutput $SequenceId
    if (Test-Path -LiteralPath $SequenceOutput) {
        if (-not $ResumeExisting) {
            throw "Sequence output is not new: $SequenceOutput"
        }
        $Manifest = Read-RawManifest $SequenceOutput
        $Observed = [int]$Manifest.committed_token_count
        if ([string]$Manifest.sequence_id -cne $SequenceId -or
            [string]$Manifest.prompt_domain -cne [string]$Record.prompt_domain -or
            $Observed -ne $Requested -or
            [string]$Manifest.run_status -ne 'complete') {
            throw (
                "Existing sequence shard cannot be resumed safely: $SequenceOutput"
            )
        }
        $ObservedTotal += $Observed
        $ManifestPath = Join-Path $SequenceOutput 'manifest.json'
        $SequenceResults += [ordered]@{
            sequence_id = $SequenceId
            split = [string]$Record.split
            prompt_domain = [string]$Record.prompt_domain
            requested_committed_tokens = $Requested
            observed_committed_tokens = $Observed
            run_status = [string]$Manifest.run_status
            manifest_path = $ManifestPath
            manifest_sha256 = (
                Get-FileHash -LiteralPath $ManifestPath -Algorithm SHA256
            ).Hash.ToLowerInvariant()
            resume_capture_token_offset = [int](
                $Manifest.resume_capture_token_offset
            )
        }
        $SetPayload = [ordered]@{
            schema = 'rankbounds-raw-capture-set-v1'
            stage_committed_token_target = $TotalCommittedTokens
            capture_token_offset = $CaptureTokenOffset
            observed_committed_tokens = $ObservedTotal
            model_sha256 = $ExpectedModelSha256
            llama_cpp_commit = $PinnedLlamaCommit
            capture_mode = 'compact'
            immutable_sequence_outputs = $true
            sequences = $SequenceResults
        }
        Write-JsonAtomic (Join-Path $ResolvedOutput 'capture_set.json') $SetPayload
        Write-Host "Verified and skipped completed shard '$SequenceId'."
        continue
    }
    $Arguments = @(
        '--mode', 'capture',
        '--model', $ResolvedModel,
        '--output', $SequenceOutput,
        '--prompt', [string]$Record.prompt_text,
        '--teacher-text', [string]$Record.continuation_text,
        '--capture-token-offset', [string]$CaptureTokenOffset,
        '--max-committed-tokens', [string]$Requested,
        '--expected-model-sha256', $ExpectedModelSha256,
        '--sample-id', "screen-$TotalCommittedTokens-$SequenceId",
        '--sequence-id', $SequenceId,
        '--prompt-domain', [string]$Record.prompt_domain,
        '--threads', [string]$Threads,
        '--ctx-size', [string]$ContextSize,
        '--queue-items', [string]$QueueItems,
        '--queue-bytes', [string]$QueueBytes,
        '--max-tensor-bytes', [string]$MaxTensorBytes,
        '--min-system-available-bytes', [string]$MinimumSystemAvailableBytes
    ) + $CaptureArguments
    Write-Host (
        "Capturing $Requested committed tokens for '$SequenceId' " +
        "($($Index + 1)/$($SequenceIds.Count))."
    )
    & $ResolvedExecutable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw (
            "Screening capture failed for '$SequenceId' with exit code " +
            "$LASTEXITCODE. Completed earlier sequence shards remain immutable."
        )
    }
    $Manifest = Read-RawManifest $SequenceOutput
    $Observed = [int]$Manifest.committed_token_count
    $ObservedTotal += $Observed
    $ManifestPath = Join-Path $SequenceOutput 'manifest.json'
    $SequenceResults += [ordered]@{
        sequence_id = $SequenceId
        split = [string]$Record.split
        prompt_domain = [string]$Record.prompt_domain
        requested_committed_tokens = $Requested
        observed_committed_tokens = $Observed
        run_status = [string]$Manifest.run_status
        manifest_path = $ManifestPath
        manifest_sha256 = (
            Get-FileHash -LiteralPath $ManifestPath -Algorithm SHA256
        ).Hash.ToLowerInvariant()
        resume_capture_token_offset = [int](
            $Manifest.resume_capture_token_offset
        )
    }
    $SetPayload = [ordered]@{
        schema = 'rankbounds-raw-capture-set-v1'
        stage_committed_token_target = $TotalCommittedTokens
        capture_token_offset = $CaptureTokenOffset
        observed_committed_tokens = $ObservedTotal
        model_sha256 = $ExpectedModelSha256
        llama_cpp_commit = $PinnedLlamaCommit
        capture_mode = 'compact'
        immutable_sequence_outputs = $true
        sequences = $SequenceResults
    }
    if (-not (Test-Path -LiteralPath $ResolvedOutput)) {
        New-Item -ItemType Directory -Path $ResolvedOutput | Out-Null
    }
    Write-JsonAtomic (Join-Path $ResolvedOutput 'capture_set.json') $SetPayload
    if ([string]$Manifest.run_status -ne 'complete') {
        throw (
            "Capture stopped cleanly at '$SequenceId' with status " +
            "'$($Manifest.run_status)'. Resume from offset " +
            "$($Manifest.resume_capture_token_offset) into a new shard."
        )
    }
    if ($Observed -ne $Requested) {
        throw (
            "Sequence '$SequenceId' committed $Observed tokens, expected " +
            "$Requested. Preserve this shard and use a new stage directory."
        )
    }
}

if ($ObservedTotal -ne $TotalCommittedTokens) {
    throw (
        "Screening set committed $ObservedTotal tokens, expected " +
        "$TotalCommittedTokens."
    )
}
Write-Host (
    "Immutable compact screening set committed: " +
    (Join-Path $ResolvedOutput 'capture_set.json')
)
