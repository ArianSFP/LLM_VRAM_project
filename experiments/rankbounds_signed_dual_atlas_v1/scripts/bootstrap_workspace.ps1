[CmdletBinding()]
param(
    [ValidateSet("before", "after")]
    [string]$Phase = "before"
)

$ErrorActionPreference = "Stop"

$WorkDir = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$SourceDir = Join-Path $RepoRoot "experiments\rankbounds_affine_certificate_v1"
$TraceSourceDir = Join-Path $RepoRoot "experiments\rankbounds_token_certification_v1"
$ProvenanceDir = Join-Path $WorkDir "provenance"

function Get-RelativePortablePath {
    param(
        [Parameter(Mandatory = $true)][string]$Base,
        [Parameter(Mandatory = $true)][string]$Path
    )
    $baseUri = [Uri]::new(($Base.TrimEnd("\") + "\"))
    $pathUri = [Uri]::new($Path)
    return [Uri]::UnescapeDataString(
        $baseUri.MakeRelativeUri($pathUri).ToString()
    ).Replace("\", "/")
}

function Get-TreeManifest {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Label,
        [string[]]$ExcludePrefixes = @()
    )

    $resolvedRoot = (Resolve-Path -LiteralPath $Root).Path
    $resolvedExcludes = @(
        $ExcludePrefixes |
            ForEach-Object {
                if (Test-Path -LiteralPath $_) {
                    (Resolve-Path -LiteralPath $_).Path.TrimEnd("\") + "\"
                } else {
                    [IO.Path]::GetFullPath($_).TrimEnd("\") + "\"
                }
            }
    )

    $enumerationErrors = @()
    $files = @(
        Get-ChildItem -LiteralPath $resolvedRoot -File -Recurse -Force `
            -ErrorAction SilentlyContinue -ErrorVariable +enumerationErrors |
            Where-Object {
                $full = $_.FullName
                -not ($resolvedExcludes | Where-Object {
                    $full.StartsWith($_, [StringComparison]::OrdinalIgnoreCase)
                })
            } |
            Sort-Object FullName
    )

    $records = [Collections.Generic.List[object]]::new()
    $unreadable = [Collections.Generic.List[object]]::new()
    $treeHasher = [Security.Cryptography.IncrementalHash]::CreateHash(
        [Security.Cryptography.HashAlgorithmName]::SHA256
    )
    $utf8 = [Text.UTF8Encoding]::new($false)
    $totalBytes = [int64]0

    foreach ($file in $files) {
        $relative = Get-RelativePortablePath -Base $resolvedRoot -Path $file.FullName
        try {
            $digest = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
        } catch {
            $unreadable.Add([ordered]@{
                path = $relative
                kind = "file_hash_error"
                error_type = $_.Exception.GetType().FullName
                message = $_.Exception.Message
            })
            continue
        }
        $length = [int64]$file.Length
        $totalBytes += $length
        $recordLine = "$relative`0$length`0$digest`n"
        $treeHasher.AppendData($utf8.GetBytes($recordLine))
        $records.Add([ordered]@{
            path = $relative
            size_bytes = $length
            sha256 = $digest
        })
    }

    foreach ($errorRecord in $enumerationErrors) {
        $target = [string]$errorRecord.TargetObject
        $portableTarget = $target
        if ($target.StartsWith($resolvedRoot, [StringComparison]::OrdinalIgnoreCase)) {
            $portableTarget = Get-RelativePortablePath -Base $resolvedRoot -Path $target
        }
        $unreadable.Add([ordered]@{
            path = $portableTarget
            kind = "enumeration_error"
            error_type = $errorRecord.Exception.GetType().FullName
            message = $errorRecord.Exception.Message
        })
    }
    foreach ($entry in ($unreadable | Sort-Object path, kind, error_type, message)) {
        $errorLine = "!unreadable`0$($entry.path)`0$($entry.kind)`0$($entry.error_type)`0$($entry.message)`n"
        $treeHasher.AppendData($utf8.GetBytes($errorLine))
    }

    $treeDigest = [BitConverter]::ToString(
        $treeHasher.GetHashAndReset()
    ).Replace("-", "").ToLowerInvariant()
    $treeHasher.Dispose()

    return [ordered]@{
        schema_version = 1
        label = $Label
        root = $resolvedRoot
        generated_utc = [DateTime]::UtcNow.ToString("o")
        hash_algorithm = "sha256"
        tree_hash_contract = "sha256(concat(path_utf8 || NUL || decimal_size || NUL || sha256_hex || LF), ordinal path order)"
        tree_sha256 = $treeDigest
        file_count = $records.Count
        total_bytes = $totalBytes
        exclusions = @($resolvedExcludes)
        unreadable_count = $unreadable.Count
        unreadable_entries = @($unreadable)
        files = $records
    }
}

New-Item -ItemType Directory -Force -Path $ProvenanceDir | Out-Null

$sourceManifest = Get-TreeManifest -Root $SourceDir -Label "source_experiment_$Phase"
$sourceManifest |
    ConvertTo-Json -Depth 8 |
    Set-Content -LiteralPath (Join-Path $ProvenanceDir "source_$Phase.json") -Encoding utf8

$traceManifest = Get-TreeManifest -Root $TraceSourceDir -Label "trace_source_experiment_$Phase"
$traceManifest |
    ConvertTo-Json -Depth 8 |
    Set-Content -LiteralPath (Join-Path $ProvenanceDir "trace_source_$Phase.json") -Encoding utf8

$outsideManifest = Get-TreeManifest `
    -Root $RepoRoot `
    -Label "repository_outside_work_dir_$Phase" `
    -ExcludePrefixes @(
        $WorkDir,
        (Join-Path $RepoRoot ".git")
    )
$outsideManifest |
    ConvertTo-Json -Depth 8 |
    Set-Content -LiteralPath (Join-Path $ProvenanceDir "repository_outside_$Phase.json") -Encoding utf8

[ordered]@{
    phase = $Phase
    source_tree_sha256 = $sourceManifest.tree_sha256
    trace_source_tree_sha256 = $traceManifest.tree_sha256
    repository_outside_tree_sha256 = $outsideManifest.tree_sha256
    source_file_count = $sourceManifest.file_count
    trace_source_file_count = $traceManifest.file_count
    repository_outside_file_count = $outsideManifest.file_count
    source_unreadable_count = $sourceManifest.unreadable_count
    trace_source_unreadable_count = $traceManifest.unreadable_count
    repository_outside_unreadable_count = $outsideManifest.unreadable_count
    source_bytes = $sourceManifest.total_bytes
    trace_source_bytes = $traceManifest.total_bytes
    repository_outside_bytes = $outsideManifest.total_bytes
} | ConvertTo-Json -Depth 4
