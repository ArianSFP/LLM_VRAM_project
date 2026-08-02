param(
    [ValidateSet('before', 'after')]
    [string]$Phase = 'before',
    [switch]$HashModel
)
$ErrorActionPreference = 'Stop'
$WorkDir = Split-Path -Parent $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
$env:TEMP = Join-Path $WorkDir 'tmp'
$env:TMP = $env:TEMP
$Python = Join-Path (Split-Path -Parent (Split-Path -Parent $WorkDir)) 'rankbounds_codex_pack_real_qwen_v2\.venv\Scripts\python.exe'
$argsList = @('-B', (Join-Path $WorkDir 'src\verify_inputs.py'), '--phase', $Phase)
if ($HashModel) { $argsList += '--hash-model' }
& $Python @argsList
exit $LASTEXITCODE
