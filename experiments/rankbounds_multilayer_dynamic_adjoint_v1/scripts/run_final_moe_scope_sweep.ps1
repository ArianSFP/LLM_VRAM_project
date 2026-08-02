param([int]$ChunkRows = 4096)
$ErrorActionPreference = 'Stop'
$work = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$repo = (Resolve-Path (Join-Path $work '..\..')).Path
$python = Join-Path $repo 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Pinned Python missing: $python" }
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $work 'tmp\pycache_final_moe'
$env:TEMP = Join-Path $work 'tmp'
$env:TMP = Join-Path $work 'tmp'
New-Item -ItemType Directory -Force -Path $env:PYTHONPYCACHEPREFIX,$env:TEMP | Out-Null
& $python -B (Join-Path $work 'src\final_moe_certificate.py') --work-dir $work --chunk-rows $ChunkRows
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
