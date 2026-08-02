[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$SourceDir = Join-Path $RepoRoot "experiments\rankbounds_affine_certificate_v1"
$TraceSourceDir = Join-Path $RepoRoot "experiments\rankbounds_token_certification_v1"
$ModelPath = Join-Path $RepoRoot "Qwen3.6-35B-A3B-Q8_0.gguf"
$ExpectedModelSha = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
$ExpectedCommit = "34ae6a40dc324236ec9b97fc7a7a88c9338aa351"

foreach ($path in @($WorkDir, $SourceDir, $TraceSourceDir, $ModelPath)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Required input is absent: $path"
    }
}

$observedModelSha = (
    Get-FileHash -LiteralPath $ModelPath -Algorithm SHA256
).Hash.ToLowerInvariant()
if ($observedModelSha -ne $ExpectedModelSha) {
    throw "Model SHA-256 mismatch: $observedModelSha"
}

$modelVerificationPath = Join-Path $WorkDir "provenance\model_verification.json"
$model = Get-Content -LiteralPath $modelVerificationPath -Raw | ConvertFrom-Json
if ($model.status -ne "verified") {
    throw "Model-verification manifest is not verified."
}
$manifestSha = if ($model.sha256_observed) {
    [string]$model.sha256_observed
} else {
    [string]$model.model.observed_sha256
}
if ($manifestSha.ToLowerInvariant() -ne $ExpectedModelSha) {
    throw "Model-verification manifest has the wrong SHA-256."
}

$geometry = $model.geometry
if (
    [int]$geometry.transformer_layers -ne 40 -or
    [int]$geometry.routed_experts_per_layer -ne 256 -or
    [int]$geometry.selected_experts_per_token -ne 8 -or
    [int]$geometry.residual_width -ne 2048 -or
    [int]$geometry.expert_intermediate_width -ne 512 -or
    [int]$geometry.vocabulary_rows -ne 248320
) {
    throw "Verified model geometry differs from the frozen contract."
}

$gitObject = git -c "safe.directory=$RepoRoot" -C $RepoRoot cat-file -t $ExpectedCommit
if ($LASTEXITCODE -ne 0 -or $gitObject.Trim() -ne "commit") {
    throw "Required source checkpoint is unavailable: $ExpectedCommit"
}

$split = Get-Content -LiteralPath (
    Join-Path $WorkDir "config\split_manifest.json"
) -Raw | ConvertFrom-Json
$splitContract = $split.sequence_split_contract
if (
    [int]$splitContract.train_sequences -ne 8 -or
    [int]$splitContract.validation_sequences -ne 4 -or
    [int]$splitContract.new_method_test_sequences -ne 4 -or
    [int]$splitContract.train_positions -ne 64 -or
    [int]$splitContract.validation_positions -ne 32 -or
    [int]$splitContract.new_method_test_positions -ne 32
) {
    throw "Split manifest differs from the frozen whole-sequence split."
}
if ($split.new_method_test_opened -ne $false) {
    throw "Split manifest reports that test was opened."
}

[ordered]@{
    status = "verified"
    work_dir = $WorkDir
    source_dir = $SourceDir
    trace_source_dir = $TraceSourceDir
    source_checkpoint = $ExpectedCommit
    model_sha256 = $observedModelSha
    transformer_layers = 40
    routed_experts_per_layer = 256
    selected_experts_per_token = 8
    residual_width = 2048
    expert_intermediate_width = 512
    vocabulary_rows = 248320
    train_sequences = 8
    validation_sequences = 4
    test_sequences = 4
    test_opened = $false
} | ConvertTo-Json -Depth 4
