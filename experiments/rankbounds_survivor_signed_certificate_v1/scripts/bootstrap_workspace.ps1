param(
    [ValidateSet("before", "after")]
    [string]$Phase = "before"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$SourceDir = Join-Path $RepoRoot "experiments\rankbounds_folded_mips_certificate_v1"
$DualSourceDir = Join-Path $RepoRoot "experiments\rankbounds_signed_dual_atlas_v1"
$TraceSourceDir = Join-Path $RepoRoot "experiments\rankbounds_token_certification_v1"
$ProvenanceDir = Join-Path $WorkDir "provenance"

function Get-RelativePath {
    param([string]$Base, [string]$Path)
    $BaseUri = [Uri](([System.IO.Path]::GetFullPath($Base).TrimEnd("\") + "\"))
    $PathUri = [Uri][System.IO.Path]::GetFullPath($Path)
    return [Uri]::UnescapeDataString($BaseUri.MakeRelativeUri($PathUri).ToString()).Replace("\", "/")
}

function Get-AggregateSha256 {
    param([object[]]$Entries)
    $Builder = [System.Text.StringBuilder]::new()
    foreach ($Entry in ($Entries | Sort-Object relative_path)) {
        [void]$Builder.Append($Entry.relative_path)
        [void]$Builder.Append([char]0)
        [void]$Builder.Append($Entry.sha256)
        [void]$Builder.Append([char]0)
        [void]$Builder.Append($Entry.bytes)
        [void]$Builder.Append("`n")
    }
    $Bytes = [System.Text.Encoding]::UTF8.GetBytes($Builder.ToString())
    $Hasher = [System.Security.Cryptography.SHA256]::Create()
    try {
        return ([System.BitConverter]::ToString($Hasher.ComputeHash($Bytes))).Replace("-", "").ToLowerInvariant()
    }
    finally {
        $Hasher.Dispose()
    }
}

function Write-Manifest {
    param(
        [string]$Name,
        [object[]]$Entries,
        [object[]]$EnumerationErrors
    )
    [int64]$TotalBytes = 0
    foreach ($Entry in $Entries) {
        $TotalBytes += [int64]$Entry["bytes"]
    }
    $Payload = [ordered]@{
        schema_version = 1
        phase = $Phase
        repository_root = $RepoRoot
        work_dir = $WorkDir
        generated_utc = [DateTime]::UtcNow.ToString("o")
        hash_algorithm = "sha256"
        file_count = $Entries.Count
        total_bytes = $TotalBytes
        aggregate_sha256 = Get-AggregateSha256 -Entries $Entries
        enumeration_errors = @($EnumerationErrors)
        files = @($Entries | Sort-Object relative_path)
    }
    $Path = Join-Path $ProvenanceDir ("{0}_{1}.json" -f $Name, $Phase)
    $Json = $Payload | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText($Path, $Json + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
}

$EnumerationErrors = @()
$RawFiles = @(Get-ChildItem -LiteralPath $RepoRoot -Recurse -File -Force -ErrorAction SilentlyContinue -ErrorVariable +EnumerationErrors)
$WorkPrefix = $WorkDir.TrimEnd("\") + "\"
$GitPrefix = (Join-Path $RepoRoot ".git").TrimEnd("\") + "\"
$OutsideFiles = @(
    $RawFiles | Where-Object {
        -not $_.FullName.StartsWith($WorkPrefix, [StringComparison]::OrdinalIgnoreCase) -and
        -not $_.FullName.StartsWith($GitPrefix, [StringComparison]::OrdinalIgnoreCase)
    }
)

$Entries = [System.Collections.Generic.List[object]]::new()
foreach ($File in ($OutsideFiles | Sort-Object FullName)) {
    $RelativePath = Get-RelativePath -Base $RepoRoot -Path $File.FullName
    $LastWriteUtc = $File.LastWriteTimeUtc.ToString("o")
    # Strict isolation hashes never trust size/mtime caches. A content change
    # that preserves both metadata fields must still change the manifest.
    $Digest = (Get-FileHash -LiteralPath $File.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $Entries.Add([ordered]@{
        relative_path = $RelativePath
        bytes = [int64]$File.Length
        last_write_utc = $LastWriteUtc
        sha256 = $Digest
    })
}

$ErrorRecords = @(
    $EnumerationErrors | ForEach-Object {
        [ordered]@{
            message = $_.Exception.Message
            target = [string]$_.TargetObject
            category = [string]$_.CategoryInfo.Category
        }
    }
)

function Select-ScopeEntries {
    param([string]$Directory)
    $Prefix = (Get-RelativePath -Base $RepoRoot -Path $Directory).TrimEnd("/") + "/"
    return @($Entries | Where-Object { $_.relative_path.StartsWith($Prefix, [StringComparison]::Ordinal) })
}

function Select-ScopeErrors {
    param([string]$Directory)
    $Prefix = $Directory.TrimEnd("\") + "\"
    return @(
        $ErrorRecords | Where-Object {
            [string]$_.target -eq $Directory -or
            ([string]$_.target).StartsWith($Prefix, [StringComparison]::OrdinalIgnoreCase)
        }
    )
}

$SourceEntries = Select-ScopeEntries -Directory $SourceDir
$DualSourceEntries = Select-ScopeEntries -Directory $DualSourceDir
$TraceEntries = Select-ScopeEntries -Directory $TraceSourceDir
$SourceErrors = Select-ScopeErrors -Directory $SourceDir
$DualSourceErrors = Select-ScopeErrors -Directory $DualSourceDir
$TraceErrors = Select-ScopeErrors -Directory $TraceSourceDir

Write-Manifest -Name "source" -Entries $SourceEntries -EnumerationErrors $SourceErrors
Write-Manifest -Name "dual_source" -Entries $DualSourceEntries -EnumerationErrors $DualSourceErrors
Write-Manifest -Name "trace_source" -Entries $TraceEntries -EnumerationErrors $TraceErrors
Write-Manifest -Name "repository_outside" -Entries @($Entries) -EnumerationErrors $ErrorRecords

$Summary = [ordered]@{
    phase = $Phase
    source_files = $SourceEntries.Count
    dual_source_files = $DualSourceEntries.Count
    trace_source_files = $TraceEntries.Count
    repository_outside_files = $Entries.Count
    enumeration_error_count = $ErrorRecords.Count
}
$Summary | ConvertTo-Json -Compress
if ($ErrorRecords.Count -gt 0) {
    throw "Recursive repository enumeration was incomplete: $($ErrorRecords.Count) error(s). Manifests were written for diagnosis, but isolation verification is blocked."
}
