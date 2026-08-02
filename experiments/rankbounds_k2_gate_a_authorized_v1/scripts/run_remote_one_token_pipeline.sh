#!/usr/bin/env bash
set -Eeuo pipefail

WORK_DIR="/workspace/projects/LLM_VRAM_project/experiments/rankbounds_k2_gate_a_authorized_v1"
REPO_ROOT="/workspace/projects/LLM_VRAM_project"
RUN_ID="runpod-ybg590yz3srvx5-20260802-01"
RUN_DIR="$WORK_DIR/runs/runpod_one_token_authorization/$RUN_ID"
PYTHON_BIN="${RANKBOUNDS_PYTHON:-python3}"
EXPECTED_COMMIT="${RANKBOUNDS_EXPECTED_IMPLEMENTATION_COMMIT:?RANKBOUNDS_EXPECTED_IMPLEMENTATION_COMMIT is required}"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$RUN_DIR"/{tables,plots,checkpoints,logs,failures}

initialize_pipeline_run() {
    "$PYTHON_BIN" -B - "$RUN_DIR" "$RUN_ID" "$EXPECTED_COMMIT" <<'PY'
import datetime
import json
import pathlib
import sys

run_dir = pathlib.Path(sys.argv[1])
run_id = sys.argv[2]
commit = sys.argv[3]
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
(run_dir / "resolved_config.json").write_text(json.dumps({
    "schema": "rankbounds-k2-runpod-one-token-pipeline-config-v1",
    "run_id": run_id,
    "implementation_commit": commit,
    "candidate": 11,
    "competitor": 1528,
    "held_out_status": "closed",
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
(run_dir / "provenance.json").write_text(json.dumps({
    "schema": "rankbounds-k2-runpod-one-token-pipeline-provenance-v1",
    "started_utc": now,
    "pod_id": "ybg590yz3srvx5",
    "volume_id": "cywrify8o4",
    "implementation_commit": commit,
    "held_out_status": "closed",
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
(run_dir / "summary.json").write_text(json.dumps({
    "schema": "rankbounds-k2-runpod-one-token-pipeline-summary-v1",
    "run_id": run_id,
    "status": "running",
    "evidence_grade": "orchestration_not_scientific_evidence",
    "held_out_status": "closed",
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
(run_dir / "STATUS.md").write_text("# Status\n\nPipeline running. Held-out data is closed.\n", encoding="utf-8")
(run_dir / "REPORT.md").write_text("# RunPod one-token authorization pipeline\n\nThis directory records orchestration only; scientific evidence remains in each authenticated stage run.\n", encoding="utf-8")
PY
}

finalize_pipeline_run() {
    local status="$1"
    "$PYTHON_BIN" -B - "$RUN_DIR" "$status" <<'PY'
import datetime
import json
import pathlib
import sys

run_dir = pathlib.Path(sys.argv[1])
status = sys.argv[2]
path = run_dir / "summary.json"
summary = json.loads(path.read_text(encoding="utf-8"))
summary["status"] = status
summary["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
(run_dir / "STATUS.md").write_text(
    f"# Status\n\nPipeline `{status}`. Held-out data remained closed.\n",
    encoding="utf-8",
)
PY
}

record_stage() {
    local stage="$1"
    local status="$2"
    "$PYTHON_BIN" -B - "$RUN_DIR/checkpoints/stages.jsonl" "$stage" "$status" <<'PY'
import datetime
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
row = {
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "stage": sys.argv[2],
    "status": sys.argv[3],
    "held_out_status": "closed",
}
with path.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(row, sort_keys=True) + "\n")
PY
}

run_stage() {
    local stage="$1"
    shift
    record_stage "$stage" running
    "$@"
    record_stage "$stage" pass
}

on_exit() {
    local code=$?
    if [[ $code -ne 0 ]]; then
        record_stage pipeline "failed_exit_$code" || true
        finalize_pipeline_run "failed_exit_$code" || true
        printf '%s\n' "$code" > "$RUN_DIR/failures/pipeline_exit_code.txt"
    fi
}
trap on_exit EXIT

initialize_pipeline_run

cd "$REPO_ROOT"
observed_commit="$(git -c safe.directory="$REPO_ROOT" rev-parse HEAD)"
if [[ "$observed_commit" != "$EXPECTED_COMMIT" ]]; then
    printf 'HEAD %s differs from frozen implementation %s\n' "$observed_commit" "$EXPECTED_COMMIT" >&2
    exit 20
fi
git -c safe.directory="$REPO_ROOT" diff --quiet -- \
    experiments/rankbounds_k2_gate_a_authorized_v1/src/vjp_runner.py \
    experiments/rankbounds_k2_gate_a_authorized_v1/src/vjp_authorization.py \
    experiments/rankbounds_k2_gate_a_authorized_v1/config/vjp_authorization.json

run_stage python_preflight "$PYTHON_BIN" -B -c 'import numpy; import torch; print(numpy.__version__, torch.__version__)'
run_stage integrity_before "$PYTHON_BIN" -B -m src.verify_inputs --phase before --hash-model
run_stage implementation_freeze "$PYTHON_BIN" -B -m src.implementation_freeze
run_stage baseline "$PYTHON_BIN" -B -m src.baseline_loader
run_stage gate_a0 "$PYTHON_BIN" -B -m src.gate_a0 \
    --run-id gate-a0-genuine-20260802-01 \
    --run-dir "$WORK_DIR/runs/gate_a0/genuine-20260802-01"
run_stage pre_gate_a_k2 "$PYTHON_BIN" -B -m src.k2_down_geometry \
    --run-id pre-gate-a-k2-genuine-20260802-01 --competitor-limit 32
run_stage gate_a1 "$PYTHON_BIN" -B -m src.gate_a1_post_diagnostic
run_stage cache_freeze "$PYTHON_BIN" -B -m src.replay_authorization freeze
run_stage cache_alignment "$PYTHON_BIN" -B -m src.replay_authorization run \
    --run-id cache-forward-alignment-genuine-20260802-01

vjp_args=(
    -B -m src.vjp_runner
    --gate-a0-artifact "$WORK_DIR/runs/gate_a0/genuine-20260802-01/summary.json"
    --gate-a1-artifact "$WORK_DIR/runs/gate_a1_genuine_post_diagnostic/summary.json"
    --cache-alignment-artifact "$WORK_DIR/artifacts/cache_forward_alignment.json"
    --cache-authorization-artifact "$WORK_DIR/artifacts/cache_forward_vjp_authorization.json"
    --run-directory "$WORK_DIR/runs/vjp_authorization/genuine-vjp-authorization-20260802-01"
    --run-id genuine-vjp-authorization-20260802-01
)
if [[ "${RANKBOUNDS_A2_RESUME:-0}" == "1" ]]; then
    vjp_args+=(--resume)
fi
run_stage gate_a2 "$PYTHON_BIN" "${vjp_args[@]}"

run_stage genuine_oracle_records "$PYTHON_BIN" -B -m src.genuine_grade_b1_runner build-record \
    --run-id genuine-k2-oracle-factory-20260802-01 \
    --competitor-limit 32
run_stage grade_b1 "$PYTHON_BIN" -B -m src.genuine_grade_b1_runner run-grade-b1 \
    --run-id genuine-grade-b1-k2-20260802-01 \
    --factory-run-id genuine-k2-oracle-factory-20260802-01 \
    --competitor-count 32
run_stage integrity_after "$PYTHON_BIN" -B -m src.verify_inputs --phase after --hash-model
record_stage pipeline pass
finalize_pipeline_run pass
