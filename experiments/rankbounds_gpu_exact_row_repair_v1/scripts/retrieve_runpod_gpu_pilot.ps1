param(
    [string]$RunpodHost = "213.173.104.10",
    [int]$Port = 14063,
    [string]$Identity = "$env:USERPROFILE\.ssh\id_ed25519_runpod",
    [string]$RunId = "runpod-gpu-pilot-20260802-01",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$KnownHosts = Join-Path $WorkDir "provenance\runpod_known_hosts"
$RemoteWorkDir = "/workspace/projects/rankbounds_gpu_exact_row_repair_v1"
$RemoteRunDir = "$RemoteWorkDir/runs/gpu_pilot/$RunId"
$LocalParent = Join-Path $WorkDir "runs\gpu_pilot"
$LocalRunDir = Join-Path $LocalParent $RunId
if ($RunId -notmatch '^[a-zA-Z0-9._-]+$') { throw "RunId contains unsupported shell characters" }
foreach ($Required in @($Identity, $KnownHosts, (Join-Path $WorkDir "artifacts\gpu_pilot\l38_l39_selected_q8.manifest.json"))) {
    if (-not (Test-Path -LiteralPath $Required -PathType Leaf)) { throw "Required retrieval file is absent: $Required" }
}
if (Test-Path -LiteralPath $LocalRunDir) {
    throw "Local run destination already exists; refusing to merge or overwrite: $LocalRunDir"
}
$SshOptions = @(
    "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes",
    "-o", "UserKnownHostsFile=$KnownHosts", "-p", "$Port", "-i", "$Identity"
)
$ScpOptions = @(
    "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes",
    "-o", "UserKnownHostsFile=$KnownHosts", "-P", "$Port", "-i", "$Identity"
)
$Remote = "root@$RunpodHost"
$RemoteCheck = "test -s '$RemoteRunDir/summary.json' -a -s '$RemoteRunDir/provenance.json' -a -s '$RemoteRunDir/tables/gpu_ambiguity.csv' -a -s '$RemoteRunDir/tables/gpu_timings.csv' -a -s '$RemoteRunDir/tables/gpu_exact_row_fallback.csv'"
if ($DryRun) {
    Write-Output "DRY RUN: no network command executed"
    Write-Output "ssh -p $Port -i `"$Identity`" $Remote $RemoteCheck"
    Write-Output "scp -r -P $Port -i `"$Identity`" ${Remote}:$RemoteRunDir `"$LocalParent`""
    Write-Output "local_destination=$LocalRunDir"
    exit 0
}
& ssh @SshOptions $Remote $RemoteCheck
if ($LASTEXITCODE -ne 0) { throw "Remote GPU pilot result is absent or incomplete" }
New-Item -ItemType Directory -Force -Path $LocalParent | Out-Null
& scp @ScpOptions -r "${Remote}:$RemoteRunDir" "$LocalParent"
if ($LASTEXITCODE -ne 0) { throw "GPU pilot result retrieval failed" }
$SummaryPath = Join-Path $LocalRunDir "summary.json"
if (-not (Test-Path -LiteralPath $SummaryPath -PathType Leaf)) { throw "Retrieved summary is absent" }
$Summary = Get-Content -LiteralPath $SummaryPath -Raw | ConvertFrom-Json
$InputManifest = Get-Content -LiteralPath (Join-Path $WorkDir "artifacts\gpu_pilot\l38_l39_selected_q8.manifest.json") -Raw | ConvertFrom-Json
if ($Summary.status -ne "complete_diagnostic" -or $Summary.input_npz_sha256 -ne $InputManifest.npz_sha256) {
    throw "Retrieved result status or authenticated input identity differs"
}
Write-Output "Retrieved and authenticated $RunId to $LocalRunDir"
