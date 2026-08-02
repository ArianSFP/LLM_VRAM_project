param(
    [Parameter(Mandatory = $true)]
    [string[]]$Root,
    [Parameter(Mandatory = $true)]
    [string]$Output,
    [string]$Label = "unspecified"
)

$ErrorActionPreference = "Stop"

function Get-Sha256File {
    param([Parameter(Mandatory = $true)][string]$LiteralPath)
    $Stream = [System.IO.File]::Open(
        $LiteralPath,
        [System.IO.FileMode]::Open,
        [System.IO.FileAccess]::Read,
        [System.IO.FileShare]::Read
    )
    try {
        $Hasher = [System.Security.Cryptography.SHA256]::Create()
        try {
            return ([BitConverter]::ToString($Hasher.ComputeHash($Stream))).Replace("-", "").ToLowerInvariant()
        }
        finally {
            $Hasher.Dispose()
        }
    }
    finally {
        $Stream.Dispose()
    }
}

function Get-TreeManifest {
    param([Parameter(Mandatory = $true)][string]$TreeRoot)
    $Resolved = (Resolve-Path -LiteralPath $TreeRoot).Path
    if (-not (Test-Path -LiteralPath $Resolved -PathType Container)) {
        throw "Not a directory: $Resolved"
    }

    $Reparse = Get-ChildItem -LiteralPath $Resolved -Recurse -Force -Attributes ReparsePoint -ErrorAction Stop |
        Select-Object -First 1
    if ($null -ne $Reparse) {
        throw "Link or reparse point is forbidden in immutable tree: $($Reparse.FullName)"
    }

    $Started = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
    $Items = @(Get-ChildItem -LiteralPath $Resolved -Recurse -File -Force -ErrorAction Stop |
        ForEach-Object {
            $Relative = $_.FullName.Substring($Resolved.Length).TrimStart("\").Replace("\", "/")
            [pscustomobject][ordered]@{
                path = $Relative
                bytes = [int64]$_.Length
                full_path = $_.FullName
            }
        } |
        Sort-Object -Property path -CaseSensitive)

    $TreeHasher = [System.Security.Cryptography.SHA256]::Create()
    $TotalBytes = [int64]0
    $Files = [System.Collections.Generic.List[object]]::new()
    try {
        foreach ($Item in $Items) {
            $Digest = Get-Sha256File -LiteralPath $Item.full_path
            $TotalBytes += $Item.bytes
            $Record = "$($Item.path)`0$($Item.bytes)`0$Digest`n"
            $RecordBytes = [System.Text.Encoding]::UTF8.GetBytes($Record)
            [void]$TreeHasher.TransformBlock($RecordBytes, 0, $RecordBytes.Length, $null, 0)
            $Files.Add([pscustomobject][ordered]@{
                path = $Item.path
                bytes = $Item.bytes
                sha256 = $Digest
            })
        }
        [void]$TreeHasher.TransformFinalBlock([byte[]]::new(0), 0, 0)
        $TreeDigest = ([BitConverter]::ToString($TreeHasher.Hash)).Replace("-", "").ToLowerInvariant()
    }
    finally {
        $TreeHasher.Dispose()
    }

    return [pscustomobject][ordered]@{
        schema = "rankbounds_recursive_sha256_manifest_v1"
        root = $Resolved
        file_count = $Files.Count
        total_bytes = $TotalBytes
        tree_sha256 = $TreeDigest
        started_utc_unix = $Started
        completed_utc_unix = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
        powershell = $PSVersionTable.PSVersion.ToString()
        platform = [System.Environment]::OSVersion.VersionString
        files = $Files
    }
}

$Destination = [System.IO.Path]::GetFullPath($Output)
$DestinationDirectory = [System.IO.Path]::GetDirectoryName($Destination)
[System.IO.Directory]::CreateDirectory($DestinationDirectory) | Out-Null

$Trees = [System.Collections.Generic.List[object]]::new()
foreach ($TreeRoot in $Root) {
    $Trees.Add((Get-TreeManifest -TreeRoot $TreeRoot))
}

$Payload = [pscustomobject][ordered]@{
    schema = "rankbounds_upstream_snapshot_v1"
    label = $Label
    generated_utc_unix = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
    trees = $Trees
}
$Temporary = "$Destination.tmp.$PID"
[System.IO.File]::WriteAllText(
    $Temporary,
    (($Payload | ConvertTo-Json -Depth 8) + [Environment]::NewLine),
    [System.Text.UTF8Encoding]::new($false)
)
[System.IO.File]::Move($Temporary, $Destination)

$Trees |
    Select-Object root, file_count, total_bytes, tree_sha256 |
    ConvertTo-Json -Depth 3

