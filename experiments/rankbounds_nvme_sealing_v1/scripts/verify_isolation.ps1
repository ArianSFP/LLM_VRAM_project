[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$WorkDir = [System.IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot "..")
).TrimEnd("\")
$RepoRoot = [System.IO.Path]::GetFullPath(
    "C:\Users\arian\LLM_VRAM_project"
).TrimEnd("\")
$Upstream = [System.IO.Path]::GetFullPath(
    "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2"
).TrimEnd("\")
$AllowedPrefix = $RepoRoot + "\experiments\rankbounds_nvme_sealing_v1\"
if (-not (($WorkDir + "\").StartsWith(
    $AllowedPrefix,
    [System.StringComparison]::OrdinalIgnoreCase
))) {
    throw "Refusing unexpected WORK_DIR: $WorkDir"
}

function New-UpstreamManifest {
    param(
        [Parameter(Mandatory = $true)][string]$OutputPath
    )
    $Files = @(
        Get-ChildItem -LiteralPath $Upstream -File -Recurse -Force |
            Sort-Object FullName
    )
    $Entries = New-Object System.Collections.Generic.List[object]
    foreach ($File in $Files) {
        $Relative = $File.FullName.Substring($Upstream.Length).
            TrimStart("\").Replace("\", "/")
        $Hash = (Get-FileHash -LiteralPath $File.FullName -Algorithm SHA256).
            Hash.ToLowerInvariant()
        $Entries.Add([pscustomobject][ordered]@{
            path = $Relative
            bytes = [int64]$File.Length
            mtime_utc = $File.LastWriteTimeUtc.ToString("o")
            sha256 = $Hash
        })
    }
    $Manifest = [pscustomobject][ordered]@{
        schema = "rankbounds-upstream-manifest-v1"
        root = $Upstream
        generated_utc = [DateTime]::UtcNow.ToString("o")
        file_count = $Entries.Count
        files = $Entries
    }
    $Manifest | ConvertTo-Json -Depth 6 |
        Set-Content -LiteralPath $OutputPath -Encoding utf8
}

$BeforePath = Join-Path $WorkDir "provenance\upstream_before.json"
$AfterPath = Join-Path $WorkDir "provenance\upstream_after.json"
if (-not (Test-Path -LiteralPath $BeforePath -PathType Leaf)) {
    throw "Missing pre-work upstream manifest: $BeforePath"
}
New-UpstreamManifest -OutputPath $AfterPath

$Before = Get-Content -LiteralPath $BeforePath -Raw | ConvertFrom-Json
$After = Get-Content -LiteralPath $AfterPath -Raw | ConvertFrom-Json
$BeforeMap = @{}
foreach ($Entry in $Before.files) {
    $BeforeMap[[string]$Entry.path] = $Entry
}
$AfterMap = @{}
foreach ($Entry in $After.files) {
    $AfterMap[[string]$Entry.path] = $Entry
}
$AllPaths = @($BeforeMap.Keys + $AfterMap.Keys | Sort-Object -Unique)
$ChangedUpstream = @(
    foreach ($Path in $AllPaths) {
        $Old = $BeforeMap[$Path]
        $New = $AfterMap[$Path]
        if (
            $null -eq $Old -or
            $null -eq $New -or
            [string]$Old.sha256 -ne [string]$New.sha256 -or
            [int64]$Old.bytes -ne [int64]$New.bytes -or
            [string]$Old.mtime_utc -ne [string]$New.mtime_utc
        ) {
            $Path
        }
    }
)

$WorkRelative = "experiments/rankbounds_nvme_sealing_v1"
$WorkExclusion = ":!$WorkRelative/**"
$TrackedChanges = @(
    git -c "safe.directory=$RepoRoot" -C $RepoRoot `
        diff --name-only -- . $WorkExclusion
    git -c "safe.directory=$RepoRoot" -C $RepoRoot `
        diff --cached --name-only -- . $WorkExclusion
) | Where-Object { $_ } | Sort-Object -Unique
$UntrackedOutside = @(
    git -c "safe.directory=$RepoRoot" -C $RepoRoot `
        ls-files --others --exclude-standard -- . $WorkExclusion
) | Where-Object { $_ } | Sort-Object -Unique

$ReparsePoints = @(
    Get-ChildItem -LiteralPath $WorkDir -Recurse -Force -ErrorAction Stop |
        Where-Object {
            ($_.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0
        }
)
$Success = (
    $ChangedUpstream.Count -eq 0 -and
    $TrackedChanges.Count -eq 0 -and
    $UntrackedOutside.Count -eq 0 -and
    $ReparsePoints.Count -eq 0
)
$Statement = if ($Success) {
    "No file outside WORK_DIR was changed."
} else {
    "BLOCKING FAILURE: at least one file outside WORK_DIR changed or a reparse point exists."
}
$Markdown = @"
# No Upstream Modifications

$Statement

- WORK_DIR: ``$WorkDir``
- UPSTREAM_DIR: ``$Upstream``
- Before file count: $($Before.file_count)
- After file count: $($After.file_count)
- Changed upstream files: $($ChangedUpstream.Count)
- Existing tracked paths changed outside WORK_DIR: $($TrackedChanges.Count)
- Untracked paths outside WORK_DIR: $($UntrackedOutside.Count)
- Reparse points inside WORK_DIR: $($ReparsePoints.Count)
- Verification UTC: $([DateTime]::UtcNow.ToString("o"))

## Changed upstream paths

$(if ($ChangedUpstream.Count) { ($ChangedUpstream | ForEach-Object { "- ``$_``" }) -join "`n" } else { "None." })

## Git paths outside WORK_DIR

$(if ($TrackedChanges.Count) { ($TrackedChanges | ForEach-Object { "- ``$_``" }) -join "`n" } else { "None." })

## Untracked paths outside WORK_DIR

$(if ($UntrackedOutside.Count) { ($UntrackedOutside | ForEach-Object { "- ``$_``" }) -join "`n" } else { "None." })
"@
$Markdown | Set-Content -LiteralPath (
    Join-Path $WorkDir "NO_UPSTREAM_MODIFICATIONS.md"
) -Encoding utf8

[pscustomobject]@{
    success = $Success
    changed_upstream_files = $ChangedUpstream.Count
    tracked_changes_outside_work_dir = $TrackedChanges.Count
    untracked_paths_outside_work_dir = $UntrackedOutside.Count
    reparse_points = $ReparsePoints.Count
    upstream_after = $AfterPath
} | ConvertTo-Json

if (-not $Success) {
    exit 2
}
