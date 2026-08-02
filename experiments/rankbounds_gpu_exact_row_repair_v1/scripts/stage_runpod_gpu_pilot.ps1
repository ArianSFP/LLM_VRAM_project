param(
    [string]$RunpodHost = "213.173.104.10",
    [int]$Port = 14063,
    [string]$Identity = "$env:USERPROFILE\.ssh\id_ed25519_runpod",
    [string]$RunId = "runpod-gpu-pilot-20260802-01",
    [switch]$Launch,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$KnownHosts = Join-Path $WorkDir "provenance\runpod_known_hosts"
$RemoteWorkDir = "/workspace/projects/rankbounds_gpu_exact_row_repair_v1"
$InputManifestPath = Join-Path $WorkDir "artifacts\gpu_pilot\l38_l39_selected_q8.manifest.json"
$StagingManifestPath = Join-Path $WorkDir "artifacts\gpu_pilot\staging_manifest.json"

if ($RunId -notmatch '^[a-zA-Z0-9._-]+$') {
    throw "RunId contains unsupported shell characters"
}
foreach ($Required in @(
    $Identity,
    $KnownHosts,
    (Join-Path $WorkDir "src\runpod_gpu_pilot.py"),
    (Join-Path $WorkDir "scripts\run_runpod_gpu_pilot.sh"),
    (Join-Path $WorkDir "artifacts\gpu_pilot\l38_l39_selected_q8.npz"),
    $InputManifestPath,
    $StagingManifestPath
)) {
    if (-not (Test-Path -LiteralPath $Required -PathType Leaf)) {
        throw "Required staging file is absent: $Required"
    }
}

$InputManifest = Get-Content -LiteralPath $InputManifestPath -Raw | ConvertFrom-Json
if ($InputManifest.schema -ne "rankbounds-gpu-exact-row-pilot-input-v1" -or $InputManifest.status -ne "authenticated_static_pack") {
    throw "GPU pilot input manifest is not an authenticated static pack"
}
$NpzPath = Join-Path $WorkDir "artifacts\gpu_pilot\l38_l39_selected_q8.npz"
$ObservedNpzHash = (Get-FileHash -LiteralPath $NpzPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($ObservedNpzHash -ne $InputManifest.npz_sha256 -or (Get-Item -LiteralPath $NpzPath).Length -ne $InputManifest.npz_bytes) {
    throw "GPU pilot NPZ differs from its authenticated manifest"
}
$StagingManifest = Get-Content -LiteralPath $StagingManifestPath -Raw | ConvertFrom-Json
if ($StagingManifest.schema -ne "rankbounds-runpod-staging-manifest-v1") {
    throw "Runpod staging manifest schema differs"
}
foreach ($Entry in $StagingManifest.files) {
    $LocalPath = Join-Path $WorkDir ($Entry.path -replace '/', '\')
    if (-not (Test-Path -LiteralPath $LocalPath -PathType Leaf)) { throw "Staged payload is absent: $LocalPath" }
    $ObservedHash = (Get-FileHash -LiteralPath $LocalPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $ObservedBytes = (Get-Item -LiteralPath $LocalPath).Length
    if ($ObservedHash -ne $Entry.sha256 -or $ObservedBytes -ne $Entry.bytes) {
        throw "Staged payload differs from staging manifest: $($Entry.path)"
    }
}

$SshOptions = @(
    "-o", "BatchMode=yes",
    "-o", "IdentitiesOnly=yes",
    "-o", "StrictHostKeyChecking=yes",
    "-o", "UserKnownHostsFile=$KnownHosts",
    "-p", "$Port",
    "-i", "$Identity"
)
$ScpOptions = @(
    "-o", "BatchMode=yes",
    "-o", "IdentitiesOnly=yes",
    "-o", "StrictHostKeyChecking=yes",
    "-o", "UserKnownHostsFile=$KnownHosts",
    "-P", "$Port",
    "-i", "$Identity"
)
$Remote = "root@$RunpodHost"
$RemotePrepare = "mkdir -p '$RemoteWorkDir/src' '$RemoteWorkDir/scripts' '$RemoteWorkDir/artifacts/gpu_pilot' '$RemoteWorkDir/runs/gpu_pilot' '$RemoteWorkDir/tmp'"
$LaunchCommand = "tmux new-session -d -s gpu-exact-row-pilot 'bash $RemoteWorkDir/scripts/run_runpod_gpu_pilot.sh $RunId'"
$RemoteVerificationParts = foreach ($Entry in $StagingManifest.files) {
    $RemotePath = "$RemoteWorkDir/$($Entry.path)"
    "echo '$($Entry.sha256)  $RemotePath' | sha256sum -c -"
}
$RemoteVerification = $RemoteVerificationParts -join " && "

if ($DryRun) {
    Write-Output "DRY RUN: no network command executed"
    Write-Output "ssh -p $Port -i `"$Identity`" root@$RunpodHost $RemotePrepare"
    Write-Output "scp -P $Port -i `"$Identity`" `"$(Join-Path $WorkDir 'src\runpod_gpu_pilot.py')`" root@${RunpodHost}:$RemoteWorkDir/src/runpod_gpu_pilot.py"
    Write-Output "scp -P $Port -i `"$Identity`" `"$(Join-Path $WorkDir 'scripts\run_runpod_gpu_pilot.sh')`" root@${RunpodHost}:$RemoteWorkDir/scripts/run_runpod_gpu_pilot.sh"
    Write-Output "scp -P $Port -i `"$Identity`" `"$NpzPath`" root@${RunpodHost}:$RemoteWorkDir/artifacts/gpu_pilot/l38_l39_selected_q8.npz"
    Write-Output "scp -P $Port -i `"$Identity`" `"$InputManifestPath`" root@${RunpodHost}:$RemoteWorkDir/artifacts/gpu_pilot/l38_l39_selected_q8.manifest.json"
    Write-Output "ssh -p $Port -i `"$Identity`" root@$RunpodHost $RemoteVerification"
    if ($Launch) { Write-Output "ssh -p $Port -i `"$Identity`" root@$RunpodHost $LaunchCommand" }
    Write-Output "npz_sha256=$ObservedNpzHash"
    Write-Output "staging_manifest=$StagingManifestPath"
    exit 0
}

& ssh @SshOptions $Remote $RemotePrepare
if ($LASTEXITCODE -ne 0) { throw "Remote directory preparation failed" }

& scp @ScpOptions (Join-Path $WorkDir "src\runpod_gpu_pilot.py") "${Remote}:$RemoteWorkDir/src/runpod_gpu_pilot.py"
if ($LASTEXITCODE -ne 0) { throw "CUDA pilot upload failed" }
& scp @ScpOptions (Join-Path $WorkDir "scripts\run_runpod_gpu_pilot.sh") "${Remote}:$RemoteWorkDir/scripts/run_runpod_gpu_pilot.sh"
if ($LASTEXITCODE -ne 0) { throw "runner upload failed" }
& scp @ScpOptions (Join-Path $WorkDir "artifacts\gpu_pilot\l38_l39_selected_q8.npz") "${Remote}:$RemoteWorkDir/artifacts/gpu_pilot/l38_l39_selected_q8.npz"
if ($LASTEXITCODE -ne 0) { throw "pilot NPZ upload failed" }
& scp @ScpOptions (Join-Path $WorkDir "artifacts\gpu_pilot\l38_l39_selected_q8.manifest.json") "${Remote}:$RemoteWorkDir/artifacts/gpu_pilot/l38_l39_selected_q8.manifest.json"
if ($LASTEXITCODE -ne 0) { throw "pilot manifest upload failed" }
& ssh @SshOptions $Remote $RemoteVerification
if ($LASTEXITCODE -ne 0) { throw "remote staged payload hash verification failed" }

if ($Launch) {
    & ssh @SshOptions $Remote $LaunchCommand
    if ($LASTEXITCODE -ne 0) { throw "tmux pilot launch failed" }
    Write-Output "Launched gpu-exact-row-pilot for $RunId"
} else {
    Write-Output "Staged only. Re-run with -Launch after confirming the pod should execute."
}
