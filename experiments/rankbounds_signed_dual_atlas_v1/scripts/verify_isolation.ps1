[CmdletBinding()]
param(
    [switch]$UseExistingAfter
)

$ErrorActionPreference = "Stop"

$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ProvenanceDir = Join-Path $WorkDir "provenance"
$Bootstrap = Join-Path $PSScriptRoot "bootstrap_workspace.ps1"

if (-not $UseExistingAfter) {
    & $Bootstrap -Phase after | Out-Null
}

$comparisons = @(
    [ordered]@{
        label = "source_experiment"
        before = "source_before.json"
        after = "source_after.json"
    },
    [ordered]@{
        label = "trace_source_experiment"
        before = "trace_source_before.json"
        after = "trace_source_after.json"
    },
    [ordered]@{
        label = "repository_outside_work_dir"
        before = "repository_outside_before.json"
        after = "repository_outside_after.json"
    }
)

$rows = @()
foreach ($comparison in $comparisons) {
    $beforePath = Join-Path $ProvenanceDir $comparison.before
    $afterPath = Join-Path $ProvenanceDir $comparison.after
    if (
        -not (Test-Path -LiteralPath $beforePath -PathType Leaf) -or
        -not (Test-Path -LiteralPath $afterPath -PathType Leaf)
    ) {
        throw "Isolation manifest is missing for $($comparison.label)."
    }
    $before = Get-Content -LiteralPath $beforePath -Raw | ConvertFrom-Json
    $after = Get-Content -LiteralPath $afterPath -Raw | ConvertFrom-Json
    $accessibleSame = (
        [string]$before.tree_sha256 -eq [string]$after.tree_sha256 -and
        [int64]$before.file_count -eq [int64]$after.file_count -and
        [int64]$before.total_bytes -eq [int64]$after.total_bytes
    )
    $beforeUnreadable = @(
        $before.unreadable_entries |
            ForEach-Object {
                "$($_.path)`0$($_.kind)`0$($_.error_type)"
            } |
            Sort-Object
    )
    $afterUnreadable = @(
        $after.unreadable_entries |
            ForEach-Object {
                "$($_.path)`0$($_.kind)`0$($_.error_type)"
            } |
            Sort-Object
    )
    $unreadableScopeStable = (
        [int]$before.unreadable_count -eq [int]$after.unreadable_count -and
        (($beforeUnreadable -join "`n") -ceq ($afterUnreadable -join "`n"))
    )
    $completeProof = (
        $accessibleSame -and
        [int]$before.unreadable_count -eq 0 -and
        [int]$after.unreadable_count -eq 0
    )
    $noUnexpectedChange = $accessibleSame -and $unreadableScopeStable
    $rows += [ordered]@{
        label = $comparison.label
        no_unexpected_accessible_change = $noUnexpectedChange
        accessible_files_unchanged = $accessibleSame
        unreadable_scope_stable = $unreadableScopeStable
        complete_immutability_proven = $completeProof
        before_tree_sha256 = [string]$before.tree_sha256
        after_tree_sha256 = [string]$after.tree_sha256
        before_file_count = [int64]$before.file_count
        after_file_count = [int64]$after.file_count
        before_total_bytes = [int64]$before.total_bytes
        after_total_bytes = [int64]$after.total_bytes
        before_unreadable_count = [int]$before.unreadable_count
        after_unreadable_count = [int]$after.unreadable_count
    }
}

$result = [ordered]@{
    schema = "rankbounds-signed-dual-isolation-comparison-v1"
    generated_utc = [DateTime]::UtcNow.ToString("o")
    status = if (
        ($rows | Where-Object {
            -not $_.no_unexpected_accessible_change
        }).Count -ne 0
    ) {
        "failure"
    } elseif (
        ($rows | Where-Object { -not $_.complete_immutability_proven }).Count -eq 0
    ) {
        "pass_complete"
    } else {
        "pass_with_preexisting_unreadable_scope"
    }
    work_dir = $WorkDir
    source_experiments_accessible_files_unchanged = (
        ($rows | Where-Object {
            $_.label -in @("source_experiment", "trace_source_experiment")
        } | Where-Object {
            -not $_.no_unexpected_accessible_change
        }).Count -eq 0
    )
    source_experiments_complete_immutability_proven = (
        ($rows | Where-Object {
            $_.label -in @("source_experiment", "trace_source_experiment")
        } | Where-Object {
            -not $_.complete_immutability_proven
        }).Count -eq 0
    )
    repository_outside_work_dir_accessible_files_unchanged = (
        ($rows | Where-Object {
            $_.label -eq "repository_outside_work_dir"
        }).no_unexpected_accessible_change
    )
    repository_outside_work_dir_complete_immutability_proven = (
        ($rows | Where-Object {
            $_.label -eq "repository_outside_work_dir"
        }).complete_immutability_proven
    )
    limitation = (
        "Pre-existing ACL-inaccessible pytest cache directories are recorded " +
        "in both manifests. Their path/error scope must remain stable, but " +
        "their contents cannot be hashed without modifying upstream permissions."
    )
    comparisons = $rows
}

$comparisonPath = Join-Path $ProvenanceDir "source_isolation_comparison.json"
$temporary = "$comparisonPath.tmp"
$result |
    ConvertTo-Json -Depth 8 |
    Set-Content -LiteralPath $temporary -Encoding utf8
Move-Item -LiteralPath $temporary -Destination $comparisonPath -Force

$result | ConvertTo-Json -Depth 8
if ($result.status -eq "failure") {
    throw "A source or repository-outside-WORK_DIR hash changed."
}
