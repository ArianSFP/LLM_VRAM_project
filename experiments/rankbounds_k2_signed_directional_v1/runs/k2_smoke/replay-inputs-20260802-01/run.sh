#!/usr/bin/env bash
set -euo pipefail
work='/workspace/projects/rankbounds_k2_signed_directional_v1'
model='/workspace/models/Qwen3.6-35B-A3B-Q8_0.gguf'
prompt='/workspace/projects/rankbounds_k2_signed_directional_v1/config/smoke_prompt.utf8.txt'
teacher='/workspace/projects/rankbounds_k2_signed_directional_v1/config/smoke_teacher.utf8.txt'
map_tsv='/workspace/projects/rankbounds_k2_signed_directional_v1/runs/graph_enumeration/replay-input-map-20260802-01/tables/k2_suffix_capture_map.tsv'
out="$work/traces/k2_smoke/replay-inputs-20260802-01"
disabled="$out/disabled"
enabled="$out/enabled"
status="$work/runs/k2_smoke/replay-inputs-20260802-01"
exe="$work/build/llama-ranktrace-k2/bin/llama-ranktrace-k2"
printf '# Status\n\n- state: running\n- evidence: paired disabled/enabled smoke traces only\n- scientific_use_authorized: false\n' > "$status/STATUS.md"
set +e
"$exe" --mode disabled --model "$model" --output "$disabled" \
  --prompt-file "$prompt" --teacher-file "$teacher" --max-committed-tokens 1 \
  --ctx-size 512 --threads 1 --enforce-q8-avx2-contract \
  --capture-map "$map_tsv" --write-final-logits \
  --max-tensor-bytes 8388608 --queue-bytes 268435456 \
  --sample-id "k2-smoke-replay-inputs-20260802-01" --sequence-id "k2-smoke-replay-inputs-20260802-01" \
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
    --sample-id "k2-smoke-replay-inputs-20260802-01" --sequence-id "k2-smoke-replay-inputs-20260802-01" \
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
    --tensors-jsonl "$enabled/tensors.jsonl" --capture-map '/workspace/projects/rankbounds_k2_signed_directional_v1/runs/graph_enumeration/replay-input-map-20260802-01/tables/k2_suffix_capture_map.json' \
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
