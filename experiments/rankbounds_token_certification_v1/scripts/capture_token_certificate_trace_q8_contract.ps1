<#
.SYNOPSIS
Captures final-block traces under the enforced Q8 AVX2 arithmetic contract.

.DESCRIPTION
This is a separate derivative of the legacy capture wrapper.  It authenticates
the q8-contract executable and requires --threads 1 plus
--enforce-q8-avx2-contract on every model invocation.  It additionally rejects
any completed manifest that does not prove RN-even, FTZ=0, DAZ=0 at both
initial and completion checks.  The legacy map, binary, and traces are not
accepted by this wrapper.

Actions:
  SelfTest             Authenticate local inputs and run backend self-test.
  Capture              Capture one selected sequence into a new trace folder.
  LegacyEquivalence    Capture one instrumented token and compare its exact
                       logits with an immutable legacy reference trace.
  CallbackEquivalence  Run identical disabled/capture evaluations and require
                       byte-identical full F32 logits.
  Corpus128            Capture 8 positions from each of 16 whole sequences;
                       supports immutable part-level resume.

No action free-runs target generation.  Capture and CallbackEquivalence always
write the complete 248,320-entry F32 logit vector for every committed token.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File `
  .\scripts\capture_token_certificate_trace_q8_contract.ps1 `
  -Action Capture -SequenceId prose_train_01 `
  -MaxCommittedTokens 1 -OutputDir traces\smoke_prose_train_01

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File `
  .\scripts\capture_token_certificate_trace_q8_contract.ps1 `
  -Action Corpus128 -OutputDir traces\pilot_128
#>
[CmdletBinding()]
param(
    [ValidateSet(
        'SelfTest',
        'Capture',
        'LegacyEquivalence',
        'CallbackEquivalence',
        'Corpus128'
    )]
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

    [string]$LegacyReferenceTrace = '',

    [string]$PythonExecutable =
        'C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe',

    [ValidateRange(1, 1)]
    [int]$Threads = 1,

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
    '27218c497631d0db9c9cb40b1137a5689f6c0330182bcdc340cd8ce31065e978'
$ExpectedArithmeticContractId =
    'llama.cpp-0e4a036-q8_0xq8_0-avx2-fma-rne-single-thread-v1'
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
    (Join-Path $WorkDir 'build\llama-ranktrace-q8-contract')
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
        $WorkDir `
        'config\token_certificate_final_block_capture_map_q8_contract_v1.json'
}
if ([string]::IsNullOrWhiteSpace($Executable)) {
    $Executable = Join-Path `
        $BuildRoot 'bin\llama-ranktrace.exe'
}
if ([string]::IsNullOrWhiteSpace($LegacyReferenceTrace)) {
    $LegacyReferenceTrace = Join-Path `
        $TraceRoot 'smoke_level0_prose_train_01_20260730'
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

function Resolve-ExistingDirectory {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Description
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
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

function Get-OrCreateUtf8InputFile {
    param(
        [Parameter(Mandatory = $true)][string]$Text,
        [Parameter(Mandatory = $true)][ValidateSet('prompt', 'teacher')]
        [string]$Kind
    )
    # Windows PowerShell 5.1 can split native argv values containing embedded
    # JSON quotes.  Content-addressed UTF-8 files preserve the exact corpus
    # bytes while keeping every model invocation unambiguous and resumable.
    $Encoding = [System.Text.UTF8Encoding]::new($false)
    $Bytes = $Encoding.GetBytes($Text)
    $Hasher = [System.Security.Cryptography.SHA256]::Create()
    try {
        $DigestBytes = $Hasher.ComputeHash($Bytes)
    } finally {
        $Hasher.Dispose()
    }
    $Digest = -join @(
        $DigestBytes | ForEach-Object { $_.ToString('x2') }
    )
    $InputRoot = [System.IO.Path]::GetFullPath(
        (Join-Path $WorkDir 'tmp\trace_inputs')
    )
    Assert-PathBelow $InputRoot $WorkDir 'Trace input cache'
    Assert-NoReparseAncestry $InputRoot $WorkDir
    if (-not (Test-Path -LiteralPath $InputRoot)) {
        New-Item -ItemType Directory -Path $InputRoot | Out-Null
    }
    Assert-NoReparseAncestry $InputRoot $WorkDir
    $Path = Join-Path $InputRoot "$Kind-$Digest.utf8.txt"
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        if ((Get-Item -LiteralPath $Path).Length -ne $Bytes.Length -or
            (Get-Sha256 $Path) -cne $Digest) {
            throw "Content-addressed trace input cache mismatch: $Path"
        }
        return $Path
    }
    $Partial = "$Path.partial.$PID"
    if (Test-Path -LiteralPath $Partial) {
        throw "Stale trace-input partial exists: $Partial"
    }
    [System.IO.File]::WriteAllBytes($Partial, $Bytes)
    [System.IO.File]::Move($Partial, $Path)
    if ((Get-Sha256 $Path) -cne $Digest) {
        throw "Trace input cache write verification failed: $Path"
    }
    return $Path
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
        'teacher forcing only',
        '--enforce-q8-avx2-contract'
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
            'rankbounds-token-certification-capture-map-q8-contract-v1' -or
        [string]$Map.capture_scope -cne 'full_final_block' -or
        [string]$Map.backend_variant -cne
            'q8_avx2_rne_single_thread_v1' -or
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
    $RequiredContract = $Map.required_arithmetic_contract
    if ([string]$RequiredContract.contract_id -cne
            $ExpectedArithmeticContractId -or
        $RequiredContract.requested -ne $true -or
        [string]$RequiredContract.status -cne
            'enforced_and_verified' -or
        $RequiredContract.grade_c_projection_arithmetic_ready -ne $true -or
        $RequiredContract.single_thread_execution -ne $true -or
        $RequiredContract.cpu_repack_disabled_at_build -ne $true -or
        [string]$RequiredContract.source_commit -cne
            $PinnedLlamaCommit -or
        $RequiredContract.floating_point_environment.supported -ne $true -or
        [int]$RequiredContract.floating_point_environment.rounding_control_bits `
            -ne 0 -or
        $RequiredContract.floating_point_environment.flush_to_zero -ne $false -or
        $RequiredContract.floating_point_environment.denormals_are_zero `
            -ne $false -or
        $RequiredContract.floating_point_environment.verified_initially `
            -ne $true -or
        $RequiredContract.floating_point_environment.verified_at_completion `
            -ne $true) {
        throw 'Capture-map Q8 AVX2 arithmetic contract is incomplete.'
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
    $Contract = $Manifest.q8_avx2_arithmetic_contract
    $Fp = $Contract.floating_point_environment
    foreach ($HexField in @('mxcsr_after', 'mxcsr_final')) {
        $Text = [string]$Fp.$HexField
        if ($Text -notmatch '^0x[0-9A-Fa-f]{8}$') {
            throw "Invalid $HexField in arithmetic contract: $Text"
        }
        $Value = [Convert]::ToUInt32($Text.Substring(2), 16)
        # DAZ bit 6, rounding-control bits 13:14, and FTZ bit 15.
        if (($Value -band [uint32]0x0000E040) -ne 0) {
            throw "MXCSR $HexField violates RN-even/FTZ=0/DAZ=0: $Text"
        }
    }
    if ([string]$Contract.contract_id -cne
            $ExpectedArithmeticContractId -or
        $Contract.requested -ne $true -or
        [string]$Contract.status -cne 'enforced_and_verified' -or
        $Contract.grade_c_projection_arithmetic_ready -ne $true -or
        $Contract.single_thread_required -ne $true -or
        $Contract.single_thread_execution -ne $true -or
        [string]$Contract.source_commit -cne $PinnedLlamaCommit -or
        $Contract.cpu_repack_disabled_at_build -ne $true -or
        [string]$Contract.expected_graph_operation -cne 'MUL_MAT_ID' -or
        [string]$Contract.weight_type -cne 'Q8_0' -or
        [string]$Contract.dynamic_activation_type -cne 'Q8_0' -or
        $Contract.runtime_kernel_identifier_observed -ne $false -or
        $Fp.supported -ne $true -or
        [string]$Fp.rounding_mode -cne
            'round_to_nearest_ties_to_even' -or
        [int]$Fp.rounding_control_bits -ne 0 -or
        $Fp.flush_to_zero -ne $false -or
        $Fp.denormals_are_zero -ne $false -or
        $Fp.verified_initially -ne $true -or
        $Fp.verified_at_completion -ne $true -or
        [int]$Fp.fe_round_after -ne 0 -or
        [int]$Fp.fe_round_final -ne 0 -or
        [int]$Manifest.execution.threads -ne 1) {
        throw "Q8 AVX2 arithmetic manifest contract failed: $ManifestPath"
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
    $PromptFile = Get-OrCreateUtf8InputFile `
        -Text ([string]$Record.prompt_text) `
        -Kind 'prompt'
    $TeacherFile = Get-OrCreateUtf8InputFile `
        -Text ([string]$Record.continuation_text) `
        -Kind 'teacher'
    $Arguments = @(
        '--mode', $Mode,
        '--model', $ResolvedModel,
        '--output', $Destination,
        '--prompt-file', $PromptFile,
        '--teacher-file', $TeacherFile,
        '--capture-token-offset', [string]$Offset,
        '--max-committed-tokens', [string]$TokenCount,
        '--expected-model-sha256', $ExpectedModelSha256,
        '--sample-id', $SampleId,
        '--sequence-id', [string]$Record.sequence_id,
        '--prompt-domain', [string]$Record.prompt_domain,
        '--threads', [string]$Threads,
        '--enforce-q8-avx2-contract',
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

if ($Action -ceq 'LegacyEquivalence') {
    if ($Resume) {
        throw '-Resume is only valid with -Action Corpus128.'
    }
    $ResolvedOutput = Resolve-OutputRoot $OutputDir $false
    New-Item -ItemType Directory -Path $ResolvedOutput | Out-Null
    $ResolvedLegacy = Resolve-ExistingDirectory `
        $LegacyReferenceTrace 'immutable legacy reference trace'
    Assert-PathBelow $ResolvedLegacy $TraceRoot 'Legacy reference trace'
    Assert-NoReparseAncestry $ResolvedLegacy $WorkDir
    $LegacyMap = Resolve-ExistingFile (
        Join-Path $WorkDir 'config\token_certificate_final_block_capture_map.json'
    ) 'legacy capture map'
    Assert-PathBelow $LegacyMap $WorkDir 'Legacy capture map'
    $LegacyManifest = Get-Content -LiteralPath (
        Join-Path $ResolvedLegacy 'manifest.json'
    ) -Raw -Encoding UTF8 | ConvertFrom-Json
    if ([string]$LegacyManifest.mode -cne 'capture' -or
        [string]$LegacyManifest.run_status -cne 'complete' -or
        [string]$LegacyManifest.sequence_id -cne $SequenceId -or
        [int]$LegacyManifest.capture_token_offset -ne $CaptureTokenOffset -or
        [int]$LegacyManifest.committed_token_count -ne
            $MaxCommittedTokens -or
        [string]$LegacyManifest.observed_model_sha256 -cne
            $ExpectedModelSha256 -or
        [string]$LegacyManifest.llama_cpp_commit -cne
            $PinnedLlamaCommit) {
        throw 'Legacy reference identity does not match the requested capture.'
    }
    # This is deliberately read-only: --no-write prevents the legacy trace
    # validator from refreshing any derived file in the immutable reference.
    & $PythonExecutable $ValidationScript `
        validate `
        --trace-dir $ResolvedLegacy `
        --capture-map $LegacyMap `
        --no-write |
        ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) {
        throw 'Immutable legacy reference trace validation failed.'
    }

    $Record = Select-CorpusRecord $Records $SequenceId
    $Instrumented = Join-Path $ResolvedOutput 'q8_contract_capture'
    $InstrumentedManifest = Invoke-TraceBackend `
        -Mode 'capture' `
        -Record $Record `
        -Destination $Instrumented `
        -Offset $CaptureTokenOffset `
        -TokenCount $MaxCommittedTokens `
        -SampleId "legacy-equivalence-$SequenceId-offset$CaptureTokenOffset" `
        -ResolvedModel $ResolvedModel `
        -ResolvedExecutable $ResolvedExecutable `
        -CaptureArguments $CaptureArguments
    if ([string]$InstrumentedManifest.run_status -cne 'complete') {
        throw 'Q8-contract side of legacy equivalence did not complete.'
    }
    Invoke-Level0Validation $Instrumented $ResolvedMap
    & $PythonExecutable $ValidationScript `
        compare-pair `
        --left-dir $ResolvedLegacy `
        --right-dir $Instrumented `
        --left-label 'legacy_six_thread_backend' `
        --right-label 'q8_contract_single_thread_backend' `
        --output-json (
            Join-Path $ResolvedOutput 'legacy_vs_q8_contract_equivalence.json'
        ) `
        --output-csv (
            Join-Path $ResolvedOutput 'legacy_vs_q8_contract_equivalence.csv'
        ) |
        ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) {
        throw (
            'Legacy versus Q8-contract logits differ. Preserve both sides ' +
            "as a blocking target-backend discrepancy: $ResolvedOutput"
        )
    }
    Write-Host (
        'PASS: byte-exact legacy versus Q8-contract logits at ' +
        $ResolvedOutput
    )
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
