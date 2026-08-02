[CmdletBinding()]
param(
    [ValidateSet(32, 64, 128)]
    [int]$MaxRank = 128,
    [string]$Python = "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe"
)

# Factor construction and the authoritative complete scan are fused so that
# the 4-GiB decoded folded head is written once beneath WORK_DIR.
& (Join-Path $PSScriptRoot "build_factor_pilot.ps1") `
    -MaxRank $MaxRank `
    -Python $Python
exit $LASTEXITCODE

