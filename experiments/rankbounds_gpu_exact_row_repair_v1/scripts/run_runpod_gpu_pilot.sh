#!/usr/bin/env bash
set -euo pipefail

work_dir=/workspace/projects/rankbounds_gpu_exact_row_repair_v1
run_id=${1:-runpod-gpu-pilot-20260802-01}
input="$work_dir/artifacts/gpu_pilot/l38_l39_selected_q8.npz"
manifest="$work_dir/artifacts/gpu_pilot/l38_l39_selected_q8.manifest.json"
run_dir="$work_dir/runs/gpu_pilot/$run_id"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="$work_dir/tmp/pycache-runpod-gpu"
export TMPDIR="$work_dir/tmp"
mkdir -p "$run_dir/logs" "$work_dir/tmp"

python -B "$work_dir/src/runpod_gpu_pilot.py" \
  --input "$input" \
  --manifest "$manifest" \
  --output-dir "$run_dir" \
  --run-id "$run_id" \
  >"$run_dir/logs/stdout.log" \
  2>"$run_dir/logs/stderr.log"
