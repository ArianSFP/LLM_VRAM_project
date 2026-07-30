param([switch]$ForceCache)
$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = (Resolve-Path (Join-Path $WorkDir "..\..")).Path
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$Arguments = @(
    (Join-Path $WorkDir "src\genuine_screens.py"),
    "--work-dir", $WorkDir,
    "--source-dir", (Join-Path $RepoRoot "experiments\rankbounds_token_certification_v1"),
    "--model", (Join-Path $RepoRoot "Qwen3.6-35B-A3B-Q8_0.gguf"),
    "--stage", "basis"
)
if ($ForceCache) { $Arguments += "--force-cache" }
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
& $Python @Arguments
exit $LASTEXITCODE
