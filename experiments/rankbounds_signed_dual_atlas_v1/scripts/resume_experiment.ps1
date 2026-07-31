[CmdletBinding()]
param(
    [switch]$PlanOnly,
    [switch]$SkipActivationCodebookResume
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Controller = Join-Path $WorkDir "src\operational_control.py"
$TaskTemp = Join-Path $WorkDir "tmp\resume_control"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Pinned project Python was not found: $Python"
}
New-Item -ItemType Directory -Force -Path $TaskTemp | Out-Null
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TaskTemp "pycache"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPATH = Join-Path $WorkDir "src"
$env:TEMP = $TaskTemp
$env:TMP = $TaskTemp
$env:TMPDIR = $TaskTemp

& $Python -B $Controller check-resume --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) {
    throw "Experiment resume prerequisites failed."
}
if ($PlanOnly) {
    Write-Output "Plan only: no scientific run was started and test remains closed."
    exit 0
}

& (Join-Path $WorkDir "scripts\build_dual_pilot.ps1") `
    -RunId "dual_pilot_k8" `
    -MaximumK 8 `
    -KValues "2,8" `
    -BlockSize 16 `
    -AuditRowLimit 16
if ($LASTEXITCODE -ne 0) {
    throw "Full train/validation K=8 dual-pilot resume failed."
}

& (Join-Path $WorkDir "scripts\run_progressive_dual.ps1") `
    -InputRunId "dual_pilot_k8" `
    -OutputRunId "progressive_dual"
if ($LASTEXITCODE -ne 0) {
    throw "Progressive-dual extraction failed after K=8."
}

if (-not $SkipActivationCodebookResume) {
    & (Join-Path $WorkDir "scripts\train_activation_codebooks.ps1") -SkipTests
    if ($LASTEXITCODE -ne 0) {
        throw "Activation-codebook checksum/resume failed."
    }
}

& (Join-Path $WorkDir "scripts\build_scalar_tables.ps1") -RunId "scalar_lookup"
if ($LASTEXITCODE -ne 0) {
    throw "Scalar-table stage failed."
}
& (Join-Path $WorkDir "scripts\build_proof_atlas.ps1") `
    -RunId "proof_atlas" `
    -CompetitorsK 8 `
    -BlockSize 32
if ($LASTEXITCODE -ne 0) {
    throw "Proof-atlas stage failed."
}

$VocabularyWrapper = Join-Path $WorkDir "scripts\build_vocabulary_tree.ps1"
if (-not (Test-Path -LiteralPath $VocabularyWrapper -PathType Leaf)) {
    throw "Resume stopped safely: build_vocabulary_tree.ps1 is not yet available."
}
& $VocabularyWrapper -RunId "vocabulary_tree"
if ($LASTEXITCODE -ne 0) {
    throw "Vocabulary-tree stage failed."
}

& (Join-Path $WorkDir "scripts\run_combined_cascade.ps1") `
    -RunId "combined_cascade"
if ($LASTEXITCODE -ne 0) {
    throw "Combined-cascade stage failed."
}
