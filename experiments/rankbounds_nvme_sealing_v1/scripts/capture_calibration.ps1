<#
.SYNOPSIS
Captures 4-8 calibration_full positions plus callback-disabled controls.

.DESCRIPTION
For every selected sequence this wrapper runs the exact teacher-forced input
twice: first with --mode disabled, then with --mode capture. Both runs write
raw F32 final logits for later ULP/absolute/relative comparison. Committed
token IDs must match immediately; output equality is recorded, not assumed.

CaptureMap must be an explicitly approved rankbounds-capture-map-v1 for
capture_mode "calibration_full". It authenticates the authoritative model,
pinned llama.cpp commit, and the unique enumeration manifest/graph hashes.
Entries are exact {"name": "...", "role": "..."} pairs. Required capture
roles are the four compact roles plus gate_reference, up_reference,
down_reference, and aggregate_reference for all 40 layers.

The materialized ffn_moe_swiglu-L tensor is captured once as x_down.
swiglu_reference is intentionally not a second callback capture: the v2
assembler derives it byte-identically from x_down. This avoids the backend's
correct rejection of duplicate exact tensor names.

.EXAMPLE
.\scripts\capture_calibration.ps1 `
  -OutputDir .\traces\raw\stage_c_calibration_4pos `
  -CaptureMap .\traces\capture_map_calibration_full.approved.json
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [Parameter(Mandatory = $true)]
    [string]$CaptureMap,

    [string[]]$SequenceIds = @(
        'prose_train_01',
        'instruction_val_01'
    ),

    [ValidateRange(1, 8)]
    [int]$TokensPerSequence = 2,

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
    'x_down',
    'gate_reference',
    'up_reference',
    'down_reference',
    'aggregate_reference'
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
        throw 'Corpus sequence IDs are not unique.'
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
        [string]$Map.capture_mode -ne 'calibration_full') {
        throw (
            'Calibration requires an approved calibration_full ' +
            'rankbounds-capture-map-v1.'
        )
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
            throw 'Each capture-map entry requires exact name and role fields.'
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
        if ($Role -eq 'swiglu_reference') {
            throw (
                'Do not duplicate ffn_moe_swiglu as swiglu_reference; capture ' +
                'it once as x_down and let the v2 assembler derive the alias.'
            )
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
            'gate_reference' { "ffn_moe_gate-$Layer" }
            'up_reference' { "ffn_moe_up-$Layer" }
            'down_reference' { "ffn_moe_down-$Layer" }
            'aggregate_reference' { "ffn_moe_out-$Layer" }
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
            throw (
                "Calibration map needs exactly one $Role tensor for every " +
                'layer 0..39.'
            )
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
    param([string]$Directory, [string]$ExpectedMode)
    $ManifestPath = Join-Path $Directory 'manifest.json'
    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
        throw "Trace backend did not commit manifest.json in $Directory"
    }
    $Manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 |
        ConvertFrom-Json
    if ([string]$Manifest.mode -ne $ExpectedMode -or
        $Manifest.model_sha256_verified_by_tool -ne $true -or
        -not [string]::Equals(
            [string]$Manifest.observed_model_sha256,
            $ExpectedModelSha256,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
        throw 'Raw manifest does not authenticate the requested calibration run.'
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
    Move-Item -LiteralPath $Partial -Destination $Path
}

$PositionCount = $TokensPerSequence * $SequenceIds.Count
if ($SequenceIds.Count -lt 2 -or $PositionCount -lt 4 -or
    $PositionCount -gt 8) {
    throw (
        'Calibration requires at least two sequences and 4-8 total committed ' +
        'positions (SequenceIds.Count * TokensPerSequence).'
    )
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
$ResolvedOutput = Resolve-NewTraceDirectory $OutputDir
$ResolvedExecutable = Resolve-TraceExecutable $Executable
$Records = @(Read-Corpus $ResolvedCorpus)
$CaptureArguments = Get-ApprovedCaptureArguments $CaptureMap
Assert-FixedBackendPolicy $ResolvedExecutable

$Pairs = @()
foreach ($SequenceId in $SequenceIds) {
    $Record = Select-CorpusRecord $Records $SequenceId
    $SequenceRoot = Join-Path $ResolvedOutput $SequenceId
    $DisabledOutput = Join-Path $SequenceRoot 'callback_disabled'
    $EnabledOutput = Join-Path $SequenceRoot 'callback_enabled'
    if ((Test-Path -LiteralPath $DisabledOutput) -or
        (Test-Path -LiteralPath $EnabledOutput)) {
        throw "Calibration output for '$SequenceId' is not new."
    }

    $CommonArguments = @(
        '--model', $ResolvedModel,
        '--prompt', [string]$Record.prompt_text,
        '--teacher-text', [string]$Record.continuation_text,
        '--capture-token-offset', [string]$CaptureTokenOffset,
        '--max-committed-tokens', [string]$TokensPerSequence,
        '--expected-model-sha256', $ExpectedModelSha256,
        '--sequence-id', [string]$SequenceId,
        '--prompt-domain', [string]$Record.prompt_domain,
        '--threads', [string]$Threads,
        '--ctx-size', [string]$ContextSize,
        '--queue-items', [string]$QueueItems,
        '--queue-bytes', [string]$QueueBytes,
        '--max-tensor-bytes', [string]$MaxTensorBytes,
        '--min-system-available-bytes', [string]$MinimumSystemAvailableBytes,
        '--write-final-logits'
    )

    Write-Host "Running callback-disabled control for '$SequenceId'."
    $DisabledArguments = @(
        '--mode', 'disabled',
        '--output', $DisabledOutput,
        '--sample-id', "calibration-disabled-$SequenceId"
    ) + $CommonArguments
    & $ResolvedExecutable @DisabledArguments
    if ($LASTEXITCODE -ne 0) {
        throw (
            "Callback-disabled calibration failed for '$SequenceId' with " +
            "exit code $LASTEXITCODE."
        )
    }
    $Disabled = Read-RawManifest $DisabledOutput 'disabled'

    Write-Host "Running callback-enabled calibration for '$SequenceId'."
    $EnabledArguments = @(
        '--mode', 'capture',
        '--output', $EnabledOutput,
        '--sample-id', "calibration-enabled-$SequenceId"
    ) + $CommonArguments + $CaptureArguments
    & $ResolvedExecutable @EnabledArguments
    if ($LASTEXITCODE -ne 0) {
        throw (
            "Callback-enabled calibration failed for '$SequenceId' with " +
            "exit code $LASTEXITCODE. The disabled shard remains immutable."
        )
    }
    $Enabled = Read-RawManifest $EnabledOutput 'capture'

    $DisabledIds = @($Disabled.committed_token_ids) |
        ConvertTo-Json -Compress
    $EnabledIds = @($Enabled.committed_token_ids) |
        ConvertTo-Json -Compress
    if ($DisabledIds -cne $EnabledIds) {
        throw (
            "Callback-enabled and disabled committed token IDs differ for " +
            "'$SequenceId'. Scientific use is blocked."
        )
    }
    if ([int]$Disabled.committed_token_count -ne $TokensPerSequence -or
        [int]$Enabled.committed_token_count -ne $TokensPerSequence -or
        [string]$Disabled.run_status -ne 'complete' -or
        [string]$Enabled.run_status -ne 'complete') {
        throw (
            "Calibration sequence '$SequenceId' did not complete the requested " +
            "$TokensPerSequence positions. Preserve outputs and resume in new shards."
        )
    }
    $DisabledHashes = @($Disabled.final_logits_raw_f32_sha256) |
        ConvertTo-Json -Compress
    $EnabledHashes = @($Enabled.final_logits_raw_f32_sha256) |
        ConvertTo-Json -Compress
    $DisabledManifestPath = Join-Path $DisabledOutput 'manifest.json'
    $EnabledManifestPath = Join-Path $EnabledOutput 'manifest.json'
    $Pairs += [ordered]@{
        sequence_id = [string]$SequenceId
        split = [string]$Record.split
        prompt_domain = [string]$Record.prompt_domain
        committed_token_count = $TokensPerSequence
        committed_token_ids_match = $true
        final_logits_bitwise_hashes_match = ($DisabledHashes -ceq $EnabledHashes)
        callback_disabled_manifest = $DisabledManifestPath
        callback_disabled_manifest_sha256 = (
            Get-FileHash -LiteralPath $DisabledManifestPath -Algorithm SHA256
        ).Hash.ToLowerInvariant()
        callback_enabled_manifest = $EnabledManifestPath
        callback_enabled_manifest_sha256 = (
            Get-FileHash -LiteralPath $EnabledManifestPath -Algorithm SHA256
        ).Hash.ToLowerInvariant()
    }
    if ($DisabledHashes -cne $EnabledHashes) {
        Write-Warning (
            "Final-logit hashes differ for '$SequenceId'. Run the ULP/absolute/" +
            'relative backend comparison before scientific trace assembly.'
        )
    }
    $Payload = [ordered]@{
        schema = 'rankbounds-callback-capture-pairs-v1'
        model_sha256 = $ExpectedModelSha256
        llama_cpp_commit = $PinnedLlamaCommit
        capture_mode = 'calibration_full'
        total_committed_positions = (
            ($Pairs | Measure-Object committed_token_count -Sum).Sum
        )
        dropped_record_count_requirement = 0
        requires_numeric_backend_comparison = $true
        pairs = $Pairs
    }
    if (-not (Test-Path -LiteralPath $ResolvedOutput)) {
        New-Item -ItemType Directory -Path $ResolvedOutput | Out-Null
    }
    Write-JsonAtomic (
        Join-Path $ResolvedOutput 'callback_capture_pairs.json'
    ) $Payload
}

Write-Host (
    'Immutable calibration pairs committed: ' +
    (Join-Path $ResolvedOutput 'callback_capture_pairs.json')
)
