[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$work = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$repo = (Resolve-Path (Join-Path $work '..\..')).Path
$python = Join-Path $repo 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Pinned Python missing: $python" }
$taskTemp = Join-Path $work 'tmp\full_moe_suffix'
$env:PYTHONDONTWRITEBYTECODE = '1'; $env:PYTHONPYCACHEPREFIX = Join-Path $taskTemp 'pycache'; $env:TEMP = $taskTemp; $env:TMP = $taskTemp
New-Item -ItemType Directory -Force -Path $env:PYTHONPYCACHEPREFIX,$taskTemp | Out-Null
Push-Location $work
try { & $python -B -m src.suffix_certificate --work-dir $work --scope complete_moe; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
finally { Pop-Location }
