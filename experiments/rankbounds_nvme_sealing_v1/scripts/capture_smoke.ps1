<#
.SYNOPSIS
Captures one compact committed token across the reviewed graph tensors.

.DESCRIPTION
The capture map must be produced only after graph enumeration and reviewed
manually. This wrapper accepts the following JSON contract:

{
  "schema": "rankbounds-capture-map-v1",
  "capture_mode": "compact",
  "approval_status": "pass",
  "model_sha256": "<authoritative SHA-256>",
  "llama_cpp_commit": "<pinned commit>",
  "enumeration_manifest_sha256": "<SHA-256>",
  "graph_sha256": "<SHA-256>",
  "captures": [
    { "name": "exact-name-from-enumeration", "role": "x_gu" }
  ],
  "semantics": {}
}

For compact capture, the map must approve exactly one x_gu,
selected_experts, routing_weights, and x_down tensor for each layer 0..39.
Wildcards, duplicate names, and missing layers are rejected. Exact repeatable
--capture NAME=ROLE arguments are constructed in deterministic
layer/role/name order.

The wrapper authenticates the pinned backend/model and locates the unique
enumeration manifest and graph under WORK_DIR\traces matching the declared
hashes. A legacy "approved": true is accepted in place of
"approval_status": "pass". A layer is inferred from each exact tensor-name
suffix "-L".

.EXAMPLE
.\scripts\capture_smoke.ps1 `
  -OutputDir .\traces\raw\stage_b_smoke_prose_train_01 `
  -CaptureMap .\traces\capture_map.approved.json `
  -SequenceId prose_train_01
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [Parameter(Mandatory = $true)]
    [string]$CaptureMap,

    [string]$SequenceId = 'prose_train_01',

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

function Get-CorpusRecord {
    param([string]$Path, [string]$Id)
    if ($Id -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$') {
        throw "Unsafe sequence_id syntax: $Id"
    }
    $Matches = @()
    foreach ($Line in Get-Content -LiteralPath $Path -Encoding UTF8) {
        if ([string]::IsNullOrWhiteSpace($Line)) { continue }
        try { $Record = $Line | ConvertFrom-Json } catch {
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
        throw "Expected one exact corpus record for '$Id'; found $($Matches.Count)."
    }
    foreach ($Field in @(
        'prompt_domain', 'prompt_text', 'continuation_text', 'split'
    )) {
        if (-not ($Matches[0].PSObject.Properties.Name -contains $Field) -or
            [string]::IsNullOrWhiteSpace([string]$Matches[0].$Field)) {
            throw "Corpus record '$Id' has an empty or missing $Field."
        }
    }
    return $Matches[0]
}

function Get-ApprovedCaptureArguments {
    param([string]$Path, [string]$CaptureMode)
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
    if ([string]$Map.schema -ne 'rankbounds-capture-map-v1') {
        throw 'Capture-map schema must be rankbounds-capture-map-v1.'
    }
    if ([string]$Map.capture_mode -ne $CaptureMode) {
        throw (
            "Capture map mode is '$($Map.capture_mode)', expected " +
            "'$CaptureMode'."
        )
    }
    $ApprovalPass = (
        (($Map.PSObject.Properties.Name -contains 'approval_status') -and
            [string]$Map.approval_status -eq 'pass') -or
        (($Map.PSObject.Properties.Name -contains 'approved') -and
            $Map.approved -eq $true)
    )
    if (-not $ApprovalPass) {
        throw (
            'Capture map requires approval_status="pass" or legacy ' +
            'approved=true.'
        )
    }
    if (-not [string]::Equals(
        [string]$Map.model_sha256,
        $ExpectedModelSha256,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw 'Capture map model_sha256 is not the authoritative model SHA.'
    }
    if (-not [string]::Equals(
        [string]$Map.llama_cpp_commit,
        $PinnedLlamaCommit,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw 'Capture map llama_cpp_commit is not the pinned backend commit.'
    }
    foreach ($HashField in @(
        'enumeration_manifest_sha256',
        'graph_sha256'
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
    if ($ManifestMatches.Count -ne 1 -or $GraphMatches.Count -ne 1) {
        throw (
            'Capture-map enumeration hashes must identify exactly one ' +
            'manifest.json and graph.jsonl under WORK_DIR\traces.'
        )
    }
    if (-not [string]::Equals(
        $ManifestMatches[0].DirectoryName,
        $GraphMatches[0].DirectoryName,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw 'Capture-map enumeration manifest and graph are from different runs.'
    }
    $Enumeration = Get-Content -LiteralPath $ManifestMatches[0].FullName `
        -Raw -Encoding UTF8 | ConvertFrom-Json
    if ([string]$Enumeration.mode -ne 'enumerate' -or
        $Enumeration.model_sha256_verified_by_tool -ne $true -or
        -not [string]::Equals(
            [string]$Enumeration.observed_model_sha256,
            $ExpectedModelSha256,
            [System.StringComparison]::OrdinalIgnoreCase
        ) -or
        -not [string]::Equals(
            [string]$Enumeration.llama_cpp_commit,
            $PinnedLlamaCommit,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
        throw 'Capture-map hashes do not resolve to an authenticated enumeration.'
    }

    $Selected = @()
    foreach ($Entry in @($Map.captures)) {
        $EntryFields = @($Entry.PSObject.Properties.Name)
        if ($EntryFields -contains 'name') {
            $Name = [string]$Entry.name
        } elseif ($EntryFields -contains 'tensor_name') {
            $Name = [string]$Entry.tensor_name
        } else {
            throw 'Capture-map entry is missing name.'
        }
        if ($EntryFields -contains 'role') {
            $Role = [string]$Entry.role
        } elseif ($EntryFields -contains 'semantic_role') {
            $Role = [string]$Entry.semantic_role
        } else {
            throw "Capture-map entry '$Name' is missing role."
        }
        if ($EntryFields -contains 'layer') {
            $Layer = [int]$Entry.layer
        } elseif ($Name -match '-([0-9]+)$') {
            $Layer = [int]$Matches[1]
        } else {
            throw (
                "Capture-map entry '$Name' needs layer or an exact '-L' suffix."
            )
        }
        if ([string]::IsNullOrWhiteSpace($Name) -or
            $Name.IndexOfAny([char[]]"*?`r`n`0=") -ge 0) {
            throw "Capture tensor name is empty or not exact/safe: '$Name'"
        }
        if ($AllowedRoles -notcontains $Role) {
            throw "Unsupported capture-map semantic role: $Role"
        }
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
            throw (
                "Capture map must approve exactly one $Role tensor for every " +
                "layer 0..39 in mode '$CaptureMode'."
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
    $Sorted = @($Selected | Sort-Object layer, semantic_role, tensor_name)
    $Arguments = @()
    foreach ($Entry in $Sorted) {
        $Arguments += @(
            '--capture',
            "$($Entry.tensor_name)=$($Entry.semantic_role)"
        )
    }
    return $Arguments
}

function Assert-CompletedRawManifest {
    param([string]$Directory, [string]$ExpectedMode)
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

if ($QueueBytes -lt ($MaxTensorBytes + 4096)) {
    throw 'QueueBytes must exceed MaxTensorBytes by at least 4096.'
}
$ResolvedModel = Resolve-ExistingFile $ModelPath 'Authoritative GGUF'
$ResolvedCorpus = Resolve-ExistingFile $CorpusPath 'Screening corpus'
Assert-PathBelow $ResolvedCorpus $WorkDir 'Corpus'
$ResolvedOutput = Resolve-NewTraceDirectory $OutputDir
$ResolvedExecutable = Resolve-TraceExecutable $Executable
$CorpusRecord = Get-CorpusRecord $ResolvedCorpus $SequenceId
$CaptureArguments = Get-ApprovedCaptureArguments $CaptureMap 'compact'

Assert-FixedBackendPolicy $ResolvedExecutable

$Arguments = @(
    '--mode', 'capture',
    '--model', $ResolvedModel,
    '--output', $ResolvedOutput,
    '--prompt', [string]$CorpusRecord.prompt_text,
    '--teacher-text', [string]$CorpusRecord.continuation_text,
    '--capture-token-offset', [string]$CaptureTokenOffset,
    '--max-committed-tokens', '1',
    '--expected-model-sha256', $ExpectedModelSha256,
    '--sample-id', "smoke-$SequenceId-$CaptureTokenOffset",
    '--sequence-id', $SequenceId,
    '--prompt-domain', [string]$CorpusRecord.prompt_domain,
    '--threads', [string]$Threads,
    '--ctx-size', [string]$ContextSize,
    '--queue-items', [string]$QueueItems,
    '--queue-bytes', [string]$QueueBytes,
    '--max-tensor-bytes', [string]$MaxTensorBytes,
    '--min-system-available-bytes', [string]$MinimumSystemAvailableBytes,
    '--write-final-logits'
) + $CaptureArguments

Write-Host (
    "Capturing one compact committed token for '$SequenceId' with " +
    "$($CaptureArguments.Count / 2) exact tensor names."
)
& $ResolvedExecutable @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "Compact smoke capture failed with exit code $LASTEXITCODE"
}
$ManifestPath = Assert-CompletedRawManifest $ResolvedOutput 'capture'
Write-Host "Immutable compact smoke capture committed: $ManifestPath"
