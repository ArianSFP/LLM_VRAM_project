param(
    [switch]$SkipUpstreamRehash
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepositoryRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$BeforeUpstream = Join-Path $WorkDir "provenance\upstream_before.json"
$AfterUpstream = Join-Path $WorkDir "provenance\upstream_after.json"
$BeforeRepository = Join-Path $WorkDir "provenance\repository_outside_workdir_before.json"
$AfterRepository = Join-Path $WorkDir "provenance\repository_outside_workdir_after.json"
$Output = Join-Path $WorkDir "provenance\isolation_verification.json"

if (-not (Test-Path -LiteralPath $BeforeUpstream -PathType Leaf)) {
    throw "Missing immutable upstream baseline: $BeforeUpstream"
}
if (-not (Test-Path -LiteralPath $BeforeRepository -PathType Leaf)) {
    throw "Missing repository status baseline: $BeforeRepository"
}

if (-not $SkipUpstreamRehash) {
    if (Test-Path -LiteralPath $AfterUpstream) {
        throw "Refusing to overwrite completed upstream after-manifest: $AfterUpstream"
    }
    & (Join-Path $PSScriptRoot "hash_tree.ps1") `
        -Root @(
            (Join-Path $RepositoryRoot "experiments\rankbounds_nvme_sealing_v1"),
            (Join-Path $RepositoryRoot "rankbounds_codex_pack_real_qwen_v2")
        ) `
        -Output $AfterUpstream `
        -Label "after"
    if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        throw "Upstream rehash failed with exit code $LASTEXITCODE"
    }
}
elseif (-not (Test-Path -LiteralPath $AfterUpstream -PathType Leaf)) {
    throw "-SkipUpstreamRehash requires an existing after-manifest: $AfterUpstream"
}

if (Test-Path -LiteralPath $AfterRepository) {
    throw "Refusing to overwrite completed repository after-snapshot: $AfterRepository"
}
& (Join-Path $PSScriptRoot "snapshot_repository_outside_workdir.ps1") -Label after
if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {
    throw "Repository after-snapshot failed with exit code $LASTEXITCODE"
}

$Before = Get-Content -LiteralPath $BeforeUpstream -Raw | ConvertFrom-Json
$After = Get-Content -LiteralPath $AfterUpstream -Raw | ConvertFrom-Json
$BeforeRepo = Get-Content -LiteralPath $BeforeRepository -Raw | ConvertFrom-Json
$AfterRepo = Get-Content -LiteralPath $AfterRepository -Raw | ConvertFrom-Json

$BeforeTrees = @{}
foreach ($Tree in $Before.trees) {
    $BeforeTrees[[System.IO.Path]::GetFullPath([string]$Tree.root).ToLowerInvariant()] = $Tree
}

$TreeComparisons = [System.Collections.Generic.List[object]]::new()
$AllTreesUnchanged = $true
foreach ($Tree in $After.trees) {
    $Key = [System.IO.Path]::GetFullPath([string]$Tree.root).ToLowerInvariant()
    if (-not $BeforeTrees.ContainsKey($Key)) {
        $AllTreesUnchanged = $false
        $TreeComparisons.Add([pscustomobject][ordered]@{
            root = $Tree.root
            status = "missing_before_tree"
            unchanged = $false
        })
        continue
    }
    $Old = $BeforeTrees[$Key]
    $Unchanged = (
        ([int64]$Old.file_count -eq [int64]$Tree.file_count) -and
        ([int64]$Old.total_bytes -eq [int64]$Tree.total_bytes) -and
        ([string]$Old.tree_sha256 -ceq [string]$Tree.tree_sha256)
    )
    if (-not $Unchanged) {
        $AllTreesUnchanged = $false
    }
    $TreeComparisons.Add([pscustomobject][ordered]@{
        root = $Tree.root
        status = $(if ($Unchanged) { "unchanged" } else { "changed" })
        unchanged = $Unchanged
        before_file_count = [int64]$Old.file_count
        after_file_count = [int64]$Tree.file_count
        before_total_bytes = [int64]$Old.total_bytes
        after_total_bytes = [int64]$Tree.total_bytes
        before_tree_sha256 = [string]$Old.tree_sha256
        after_tree_sha256 = [string]$Tree.tree_sha256
    })
}
if ($TreeComparisons.Count -ne $Before.trees.Count) {
    $AllTreesUnchanged = $false
}

$RepositoryUnchanged = (
    ([int64]$BeforeRepo.status_line_count -eq [int64]$AfterRepo.status_line_count) -and
    ([string]$BeforeRepo.canonical_status_sha256 -ceq [string]$AfterRepo.canonical_status_sha256)
)
$Passed = $AllTreesUnchanged -and $RepositoryUnchanged
$Payload = [pscustomobject][ordered]@{
    schema = "rankbounds_token_certification_isolation_audit_v1"
    generated_utc = [DateTime]::UtcNow.ToString("o")
    work_dir = $WorkDir
    upstream_unchanged = $AllTreesUnchanged
    repository_outside_workdir_unchanged = $RepositoryUnchanged
    passed = $Passed
    upstream_tree_comparisons = $TreeComparisons
    repository_comparison = [pscustomobject][ordered]@{
        status = $(if ($RepositoryUnchanged) { "unchanged" } else { "changed" })
        before_status_line_count = [int64]$BeforeRepo.status_line_count
        after_status_line_count = [int64]$AfterRepo.status_line_count
        before_canonical_status_sha256 = [string]$BeforeRepo.canonical_status_sha256
        after_canonical_status_sha256 = [string]$AfterRepo.canonical_status_sha256
    }
}

$Temporary = "$Output.tmp.$PID"
[System.IO.File]::WriteAllText(
    $Temporary,
    (($Payload | ConvertTo-Json -Depth 8) + [Environment]::NewLine),
    [System.Text.UTF8Encoding]::new($false)
)
[System.IO.File]::Move($Temporary, $Output)

$Payload |
    Select-Object passed,upstream_unchanged,repository_outside_workdir_unchanged |
    ConvertTo-Json

if (-not $Passed) {
    throw "Isolation audit failed. See $Output"
}
