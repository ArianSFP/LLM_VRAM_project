[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9._-]+$')][string]$RunId,
    [ValidatePattern('^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemotePromptFile = '/workspace/projects/rankbounds_k2_signed_directional_v1/config/smoke_prompt.utf8.txt',
    [ValidatePattern('^/workspace/projects/[A-Za-z0-9._/-]+$')][string]$RemoteTeacherFile = '/workspace/projects/rankbounds_k2_signed_directional_v1/config/smoke_teacher.utf8.txt',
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
if (-not $RemotePromptFile.StartsWith($RemoteWorkDir + '/', [StringComparison]::Ordinal) -or
    -not $RemoteTeacherFile.StartsWith($RemoteWorkDir + '/', [StringComparison]::Ordinal)) {
    throw 'Smoke prompt and teacher files must remain below RemoteWorkDir.'
}
if ($ExpectedHours -gt 2 -and -not $ApproveLongRun) {
    throw "Expected duration is $ExpectedHours hours; explicit long-run approval is required."
}

$session = "k2-enum-$RunId"
$template = @'
set -euo pipefail
work='__WORK__'
model='__MODEL__'
prompt='__PROMPT__'
teacher='__TEACHER__'
run_id='__RUN__'
session='__SESSION__'
exe="$work/build/llama-ranktrace-k2/bin/llama-ranktrace-k2"
out="$work/traces/graph_enumeration/$run_id"
status="$work/runs/graph_enumeration/$run_id"
test -x "$exe"
test -f "$model"
test -f "$prompt"
test -f "$teacher"
test ! -e "$out"
test ! -e "$status"
if tmux has-session -t "$session" 2>/dev/null; then echo 'tmux session exists' >&2; exit 30; fi
mkdir -p "$status/logs" "$status/tables" "$status/plots" "$status/checkpoints" "$status/failures"
runner="$status/run.sh"
cat > "$runner" <<'RUNNER'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
work='__WORK__'
model='__MODEL__'
prompt='__PROMPT__'
teacher='__TEACHER__'
out="$work/traces/graph_enumeration/__RUN__"
status="$work/runs/graph_enumeration/__RUN__"
exe="$work/build/llama-ranktrace-k2/bin/llama-ranktrace-k2"
printf '# Status\n\n- state: running\n- evidence: graph enumeration only\n' > "$status/STATUS.md"
set +e
"$exe" --mode enumerate --model "$model" --output "$out" \
  --prompt-file "$prompt" --teacher-file "$teacher" --max-committed-tokens 1 \
  --ctx-size 512 --threads 1 --enforce-q8-avx2-contract \
  --max-tensor-bytes 8388608 --queue-bytes 268435456 \
  --sample-id "k2-enumeration-__RUN__" --sequence-id "k2-enumeration-__RUN__" \
  --prompt-domain trace_smoke > "$status/logs/backend.log" 2>&1
code=$?
if [ "$code" -eq 0 ]; then
  python3 -B "$work/src/graph_enumeration.py" inventory \
    --graph "$out/graph.jsonl" --output-dir "$status/tables" \
    >> "$status/logs/backend.log" 2>&1
  code=$?
fi
if [ "$code" -eq 0 ]; then state=completed; else state=failed; fi
printf '# Status\n\n- state: %s\n- evidence: graph enumeration only\n- exit_code: %s\n- scientific_capture_launched: false\n' "$state" "$code" > "$status/STATUS.md"
exit "$code"
RUNNER
chmod 700 "$runner"
tmux new-session -d -s "$session" "bash '$runner'"
tmux list-sessions -F '#{session_name}' | grep -Fx "$session"
'@
$script = $template.Replace('__WORK__', $RemoteWorkDir).Replace('__MODEL__', $RemoteModel).Replace('__PROMPT__', $RemotePromptFile).Replace('__TEACHER__', $RemoteTeacherFile).Replace('__RUN__', $RunId).Replace('__SESSION__', $session)
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($script))
& ssh.exe -- $Alias "printf '%s' '$encoded' | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw "Graph-enumeration launch failed: $LASTEXITCODE" }
Write-Host "Graph enumeration launched in tmux session '$session'; this is not a scientific capture."
