[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9._-]+$')][string]$RunId,
    [string]$Alias = 'runpod-llm-vram',
    [string]$RemoteWorkDir = '/workspace/projects/rankbounds_k2_signed_directional_v1'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($Alias -notmatch '^[A-Za-z0-9._-]+$') { throw 'Unsafe SSH alias.' }
if ($RemoteWorkDir -notmatch '^/workspace/projects/[A-Za-z0-9._/-]+$') {
    throw 'RemoteWorkDir must remain below /workspace/projects.'
}

$template = @'
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
work='__WORK__'
run_id='__RUN__'
capture="$work/traces/k2_smoke/$run_id"
disabled="$capture/disabled"
enabled="$capture/enabled"
output="$work/runs/k2_smoke/$run_id/retained_equivalence"
test -f "$disabled/manifest.json"
test -f "$enabled/manifest.json"
test ! -e "$output"
python3 -B "$work/src/retained_output_equivalence.py" \
  --callback-disabled "$disabled" \
  --callback-enabled "$enabled" \
  --output-directory "$output"
test -f "$output/retained_output_equivalence.json"
test -f "$output/retained_output_equivalence.csv"
test -f "$output/RETAINED_OUTPUT_EQUIVALENCE.md"
python3 -B - "$output/retained_output_equivalence.json" <<'PY'
import json
import pathlib
import sys
result = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
if result.get('status') != 'pass' or result.get('scientific_use_authorized') is not True:
    raise SystemExit('retained-output audit did not authorize genuine scientific use')
print('retained-output-equivalence-pass')
PY
'@

$script = $template.Replace('__WORK__', $RemoteWorkDir).Replace('__RUN__', $RunId)
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($script))
& ssh.exe -- $Alias "printf '%s' '$encoded' | base64 -d | bash"
if ($LASTEXITCODE -ne 0) {
    throw "Remote retained-output equivalence audit failed: $LASTEXITCODE"
}
