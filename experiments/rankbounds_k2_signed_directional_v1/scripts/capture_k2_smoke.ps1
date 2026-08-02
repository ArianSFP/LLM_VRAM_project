[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9._-]+$')][string]$RunId,
    [ValidatePattern('^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemotePromptFile = '/workspace/projects/rankbounds_k2_signed_directional_v1/config/smoke_prompt.utf8.txt',
    [ValidatePattern('^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemoteTeacherFile = '/workspace/projects/rankbounds_k2_signed_directional_v1/config/smoke_teacher.utf8.txt',
    [Parameter(Mandatory)][ValidatePattern('^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemoteGraphJsonl,
    [Parameter(Mandatory)][ValidatePattern('^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemoteCaptureMapJson,
    [Parameter(Mandatory)][ValidatePattern('^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemoteCaptureMapTsv,
    [string]$Alias = 'runpod-llm-vram',
    [string]$RemoteWorkDir = '/workspace/projects/rankbounds_k2_signed_directional_v1',
    [string]$RemoteModel = '/workspace/models/Qwen3.6-35B-A3B-Q8_0.gguf',
    [ValidateRange(0.01, 1000)][double]$ExpectedHours = 1,
    [switch]$ApproveLongRun
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($Alias -notmatch '^[A-Za-z0-9._-]+$') { throw 'Unsafe SSH alias.' }
if ($RemoteWorkDir -notmatch '^/workspace/projects/[A-Za-z0-9._/-]+$') { throw 'Unsafe remote work path.' }
if ($RemoteModel -notmatch '^/workspace/models/[A-Za-z0-9._/-]+$') { throw 'Unsafe remote model path.' }
foreach ($path in @($RemotePromptFile, $RemoteTeacherFile, $RemoteGraphJsonl, $RemoteCaptureMapJson, $RemoteCaptureMapTsv)) {
    if (-not $path.StartsWith($RemoteWorkDir + '/', [StringComparison]::Ordinal)) {
        throw "Experiment input must remain below RemoteWorkDir: $path"
    }
}
if ($ExpectedHours -gt 2 -and -not $ApproveLongRun) {
    throw "Expected duration is $ExpectedHours hours; explicit long-run approval is required."
}

$session = "k2-smoke-$RunId"
$template = @'
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
work='__WORK__'
model='__MODEL__'
prompt='__PROMPT__'
teacher='__TEACHER__'
graph='__GRAPH__'
map_json='__MAPJSON__'
map_tsv='__MAPTSV__'
run_id='__RUN__'
session='__SESSION__'
exe="$work/build/llama-ranktrace-k2/bin/llama-ranktrace-k2"
out="$work/traces/k2_smoke/$run_id"
status="$work/runs/k2_smoke/$run_id"
test -x "$exe"
test -f "$model"
test -f "$prompt"
test -f "$teacher"
test -f "$graph"
test -f "$map_json"
test -f "$map_tsv"
test ! -e "$out"
test ! -e "$status"
python3 -B "$work/src/graph_enumeration.py" validate-map \
  --graph "$graph" --capture-map "$map_json" --backend-tsv "$map_tsv"
if tmux has-session -t "$session" 2>/dev/null; then echo 'tmux session exists' >&2; exit 40; fi
mkdir -p "$status/logs" "$status/tables" "$status/plots" "$status/checkpoints" "$status/failures"
runner="$status/run.sh"
cat > "$runner" <<'RUNNER'
#!/usr/bin/env bash
set -euo pipefail
work='__WORK__'
model='__MODEL__'
prompt='__PROMPT__'
teacher='__TEACHER__'
map_tsv='__MAPTSV__'
out="$work/traces/k2_smoke/__RUN__"
disabled="$out/disabled"
enabled="$out/enabled"
status="$work/runs/k2_smoke/__RUN__"
exe="$work/build/llama-ranktrace-k2/bin/llama-ranktrace-k2"
printf '# Status\n\n- state: running\n- evidence: paired disabled/enabled smoke traces only\n- scientific_use_authorized: false\n' > "$status/STATUS.md"
set +e
"$exe" --mode disabled --model "$model" --output "$disabled" \
  --prompt-file "$prompt" --teacher-file "$teacher" --max-committed-tokens 1 \
  --ctx-size 512 --threads 1 --enforce-q8-avx2-contract \
  --capture-map "$map_tsv" --write-final-logits \
  --max-tensor-bytes 8388608 --queue-bytes 268435456 \
  --sample-id "k2-smoke-__RUN__" --sequence-id "k2-smoke-__RUN__" \
  --prompt-domain trace_smoke > "$status/logs/disabled.log" 2>&1
disabled_code=$?
enabled_code=99
sidecar_code=99
audit_code=99
equivalence_code=99
if [ "$disabled_code" -eq 0 ]; then
  "$exe" --mode capture --model "$model" --output "$enabled" \
    --prompt-file "$prompt" --teacher-file "$teacher" --max-committed-tokens 1 \
    --ctx-size 512 --threads 1 --enforce-q8-avx2-contract \
    --capture-map "$map_tsv" --write-final-logits \
    --max-tensor-bytes 8388608 --queue-bytes 268435456 \
    --sample-id "k2-smoke-__RUN__" --sequence-id "k2-smoke-__RUN__" \
    --prompt-domain trace_smoke > "$status/logs/enabled.log" 2>&1
  enabled_code=$?
fi
if [ "$disabled_code" -eq 0 ] && [ "$enabled_code" -eq 0 ]; then
  python3 -B - "$enabled" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
contract = manifest["replay_input_capture"]
assert contract["schema"] == "rankbounds-k2-replay-input-capture-v1"
assert contract["records_per_token"] == 5
assert contract["record_count"] == 5
assert contract["payload_bytes_per_token"] == 5152
assert contract["total_payload_bytes"] == 5152
assert contract["attention_kv_extent"] == 256
assert contract["rope_verifier_equality"] is True
raw_files = {item["path"]: item for item in manifest["raw_files"]}
for name in ("replay_inputs.jsonl", "replay_inputs.bin"):
    path = root / name
    payload = path.read_bytes()
    assert raw_files[name]["bytes"] == len(payload)
    assert raw_files[name]["sha256"] == hashlib.sha256(payload).hexdigest()
assert (root / "replay_inputs.bin").stat().st_size == 5152
records = [
    json.loads(line)
    for line in (root / "replay_inputs.jsonl").read_text(encoding="utf-8").splitlines()
]
assert [item["semantic_role"] for item in records] == contract["semantic_roles"]
assert all(item["attention_kv_extent"] == 256 for item in records)
assert not list(root.rglob("*.partial"))
PY
  sidecar_code=$?
fi
if [ "$disabled_code" -eq 0 ] && [ "$enabled_code" -eq 0 ] && [ "$sidecar_code" -eq 0 ]; then
  python3 -B "$work/src/graph_enumeration.py" audit-capture \
    --tensors-jsonl "$enabled/tensors.jsonl" --capture-map '__MAPJSON__' \
    > "$status/tables/capture_metadata_audit.json" 2> "$status/logs/capture_metadata_audit.log"
  audit_code=$?
fi
if [ "$disabled_code" -eq 0 ] && [ "$enabled_code" -eq 0 ] && [ "$sidecar_code" -eq 0 ] && [ "$audit_code" -eq 0 ]; then
  python3 -B "$work/src/retained_output_equivalence.py" \
    --callback-disabled "$disabled" --callback-enabled "$enabled" \
    --output-directory "$status/retained_equivalence" \
    > "$status/logs/retained_equivalence.log" 2>&1
  equivalence_code=$?
fi
if [ "$disabled_code" -eq 0 ] && [ "$enabled_code" -eq 0 ] && [ "$sidecar_code" -eq 0 ] && [ "$audit_code" -eq 0 ] && [ "$equivalence_code" -eq 0 ]; then
  state=paired_smoke_complete_equivalence_and_replay_sidecars_pass
  code=0
else
  state=failed
  code=1
fi
printf '# Status\n\n- state: %s\n- evidence: paired disabled/enabled smoke traces plus exact replay-input raw sidecars\n- disabled_exit_code: %s\n- enabled_exit_code: %s\n- replay_sidecar_audit_exit_code: %s\n- metadata_audit_exit_code: %s\n- retained_equivalence_exit_code: %s\n- instrumentation_equivalence: %s\n- replay_readiness: raw_replay_input_sidecars_complete_pending_fail_closed_assembly\n- scientific_use_authorized: false\n' "$state" "$disabled_code" "$enabled_code" "$sidecar_code" "$audit_code" "$equivalence_code" "$([ "$equivalence_code" -eq 0 ] && printf pass || printf failed)" > "$status/STATUS.md"
exit "$code"
RUNNER
chmod 700 "$runner"
tmux new-session -d -s "$session" "bash '$runner'"
tmux list-sessions -F '#{session_name}' | grep -Fx "$session"
'@
$script = $template.Replace('__WORK__', $RemoteWorkDir).Replace('__MODEL__', $RemoteModel).Replace('__PROMPT__', $RemotePromptFile).Replace('__TEACHER__', $RemoteTeacherFile).Replace('__GRAPH__', $RemoteGraphJsonl).Replace('__MAPJSON__', $RemoteCaptureMapJson).Replace('__MAPTSV__', $RemoteCaptureMapTsv).Replace('__RUN__', $RunId).Replace('__SESSION__', $session)
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($script))
& ssh.exe -- $Alias "printf '%s' '$encoded' | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw "K=2 smoke-capture launch failed: $LASTEXITCODE" }
Write-Host "Paired disabled/enabled smoke runs launched in tmux session '$session'. Scientific use remains blocked unless the embedded three-way retained-output audit passes."
