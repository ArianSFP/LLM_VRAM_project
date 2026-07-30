param(
    [string]$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Required = @(
    "config", "provenance", "src", "tests", "scripts", "patches", "corpus",
    "traces", "artifacts", "runs", "build", "tmp"
)
foreach ($Name in $Required) {
    $Path = Join-Path $WorkDir $Name
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Path $Path | Out-Null
    }
}

$Snapshot = Join-Path $WorkDir "provenance\upstream_before.json"
if (Test-Path -LiteralPath $Snapshot) {
    throw "Refusing to overwrite immutable baseline: $Snapshot"
}

& (Join-Path $WorkDir "scripts\hash_tree.ps1") `
    -Label before `
    -Root @(
        (Join-Path $RepositoryRoot "experiments\rankbounds_nvme_sealing_v1"),
        (Join-Path $RepositoryRoot "rankbounds_codex_pack_real_qwen_v2")
    ) `
    -Output $Snapshot
