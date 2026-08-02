param([string]$RunId = "resume-audit-20260802-01")

$ErrorActionPreference = "Stop"
$WorkDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent (Split-Path -Parent $WorkDir)
$Python = Join-Path $RepoRoot "rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkDir "tmp\pycache"
$env:TEMP = Join-Path $WorkDir "tmp"
$env:TMP = $env:TEMP
Push-Location $WorkDir
try {
    & $Python -B -m src.stage_status --category "resume" --run-id $RunId --stage "RESUME_EXPERIMENT" --reason "automatic_stage_advance_blocked;_Gate_A_and_trace_capability_must_be_re_audited_before_new_scientific_input_is_opened"
    $RunExit = $LASTEXITCODE
} finally { Pop-Location }
if ($RunExit -ne 2) { throw "Unexpected resume audit exit code $RunExit" }
throw "Resume audit is fail-closed; run the explicitly authorized next-stage wrapper after reviewing STATUS.md"
