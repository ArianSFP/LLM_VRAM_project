param(
    [string]$Selection = "",
    [switch]$WriteBlockedFreeze,
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$workDir = Split-Path -Parent $PSScriptRoot
if (-not $Selection) {
    $Selection = Join-Path $workDir "artifacts\validation_selected_operating_point.json"
}
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $workDir "tmp\pycache"
$arguments = @(
    (Join-Path $workDir "src\freeze_operating_point.py"),
    "--selection", $Selection
)
if ($WriteBlockedFreeze) { $arguments += "--force-blocked-freeze" }
& $Python @arguments
exit $LASTEXITCODE

