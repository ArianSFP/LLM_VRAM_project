[CmdletBinding()]
param(
    [ValidateSet("before", "after")]
    [string]$Phase = "before"
)

$ErrorActionPreference = "Stop"
$WorkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$PinnedPython = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Python = if (Test-Path -LiteralPath $PinnedPython -PathType Leaf) { $PinnedPython } else { "python" }
$ExpectedBranch = "agent/rankbounds-adaptive-survivor-refinement-v1"
$ObservedBranch = (& git -c "safe.directory=$($RepoRoot.Replace('\','/'))" -C $RepoRoot branch --show-current).Trim()
if ($LASTEXITCODE -ne 0 -or $ObservedBranch -ne $ExpectedBranch) {
    throw "Workspace branch mismatch: expected $ExpectedBranch, observed $ObservedBranch"
}

foreach ($Directory in @(
    "config", "provenance", "src", "tests", "scripts", "databases",
    "artifacts", "runs", "plots", "tmp", "vendor"
)) {
    [void](New-Item -ItemType Directory -Force -Path (Join-Path $WorkDir $Directory))
}
$TempDir = Join-Path $WorkDir "tmp\bootstrap"
[void](New-Item -ItemType Directory -Force -Path $TempDir)
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $TempDir "pycache"
$env:TEMP = $TempDir
$env:TMP = $TempDir
$Program = Join-Path $WorkDir "src\provenance.py"
& $Python -B $Program --work-dir $WorkDir --phase $Phase
if ($LASTEXITCODE -ne 0) { throw "Provenance $Phase capture failed: $LASTEXITCODE" }
