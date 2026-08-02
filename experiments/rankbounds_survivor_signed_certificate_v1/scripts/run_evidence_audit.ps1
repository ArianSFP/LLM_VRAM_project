[CmdletBinding()]
param([switch]$SkipTests)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$SourceDir = Join-Path $RepoRoot "experiments\rankbounds_folded_mips_certificate_v1"
$DualDir = Join-Path $RepoRoot "experiments\rankbounds_signed_dual_atlas_v1"
$TraceDir = Join-Path $RepoRoot "experiments\rankbounds_token_certification_v1"
$ExpectedCommit = "ab7572fab6a0e2864c6234dc9199d0aa60c163e8"
$ResolvedCommit = (& git -c "safe.directory=$($RepoRoot.Replace('\', '/'))" rev-parse agent/rankbounds-folded-mips-certificate-v1).Trim()

if ($ResolvedCommit -ne $ExpectedCommit) { throw "Source branch moved: $ResolvedCommit" }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Pinned Python missing: $Python" }
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHASHSEED = "0"
$env:PYTEST_ADDOPTS = "-p no:cacheprovider"

if (-not $SkipTests) {
    & $Python -B -m pytest -p no:cacheprovider --basetemp (Join-Path $WorkDir "tmp\pytest_evidence") -q (Join-Path $WorkDir "tests\test_evidence_audit.py")
    if ($LASTEXITCODE -ne 0) { throw "Evidence-audit tests failed: $LASTEXITCODE" }
}
& $Python -B (Join-Path $WorkDir "src\evidence_audit.py") `
    --repo-root $RepoRoot --work-dir $WorkDir --source-dir $SourceDir `
    --dual-source-dir $DualDir --trace-source-dir $TraceDir
if ($LASTEXITCODE -ne 0) { throw "Evidence audit failed: $LASTEXITCODE" }
